"""
EuroSAT land-cover tester
-------------------------
Click a real satellite map to place the capture square, press "Capture map & analyze", and all
four trained models (TinyVGG, AlexNet, MobileNetV2, ResNet-18) classify that patch.

Run:   streamlit run app.py
Needs: a folder with <ModelName>.pth files (default: ./saved_models)
"""
import io
import os
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as T
from folium.raster_layers import WmsTileLayer
from PIL import Image
from streamlit_folium import st_folium

st.set_page_config(page_title="EuroSAT land-cover tester", page_icon="🛰️", layout="wide")

# =============================================================================
# Constants
# =============================================================================
CLASS_NAMES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
               "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
num_classes = len(CLASS_NAMES)          # the architectures below read this name

DEFAULT_SIZE = {"TinyVGG": 64, "AlexNet": 227, "MobileNetV2": 224, "ResNet-18": 224}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

NATIVE_PX = 64            # EuroSAT patch size in pixels
FETCH_PX = 256            # download at 4x, then average down to 64 (like a 10 m sensor pixel)
HEADERS = {"User-Agent": "EuroSAT-model-tester/1.0 (student project)"}

EOX_WMS = "https://tiles.maps.eox.at/wms"
EOX_ATTR = ("Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH "
            "(Contains modified Copernicus Sentinel data 2020)")
ESRI_EXPORT = "https://server.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/export"
ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_ATTR = "Esri, Maxar, Earthstar Geographics, and the GIS User Community"

SOURCES = {
    "Sentinel-2 cloudless 2020 (EOX, 10 m) - same sensor as the training data": "eox",
    "Esri World Imagery (high resolution)": "esri",
}

# Approximate starting points - pan around to find a good patch
EUROPE_PRESETS = {
    "Po Valley farmland, Italy (crops)": (45.050, 10.950),
    "Black Forest, Germany (forest)": (48.180, 8.200),
    "Saint-Emilion vineyards, France (permanent crop)": (44.915, -0.140),
    "Amstelveen, Netherlands (residential)": (52.300, 4.860),
    "Port of Rotterdam (industrial)": (51.950, 4.050),
    "IJsselmeer, Netherlands (lake)": (52.800, 5.300),
}
CAMBODIA_PRESETS = {
    "Phnom Penh city (residential)": (11.556, 104.928),
    "Mekong near Phnom Penh (river)": (11.590, 104.956),
    "Battambang rice plains (annual crop)": (13.020, 103.100),
    "Cardamom Mountains (forest)": (12.000, 103.300),
    "Chup rubber plantations (permanent crop)": (11.970, 105.520),
    "Tonle Sap lake (lake)": (12.850, 104.050),
    "Gulf of Thailand off Sihanoukville (sea)": (10.450, 103.350),
    "Angkor Wat area (temples and forest)": (13.4125, 103.867),
}

# Each region is a hard border for the map: bounds = (south, west, north, east)
REGIONS = {
    "Europe (EuroSAT training area)": dict(
        bounds=(34.0, -11.0, 71.5, 45.0), min_zoom=4, default=(45.050, 10.950), presets=EUROPE_PRESETS),
    "Cambodia (outside the training area)": dict(
        bounds=(9.8, 101.8, 15.0, 108.0), min_zoom=7, default=(11.556, 104.928), presets=CAMBODIA_PRESETS),
}
FIRST_REGION = next(iter(REGIONS))

# =============================================================================
# Architectures (copied verbatim from the notebook so the weights load exactly)
# =============================================================================
hidden = 10    # channels in every conv layer (the classic TinyVGG uses 10)


def build_tinyvgg():
  # input: 3 x 64 x 64
  return nn.Sequential(
      # ---------- Block 1 ----------
      # 3 x 64 x 64 -> 10 x 64 x 64
      nn.Conv2d(3, hidden, kernel_size=3, padding=1),
      nn.ReLU(),
      # 10 x 64 x 64 -> 10 x 64 x 64
      nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
      nn.ReLU(),
      # 10 x 64 x 64 -> 10 x 32 x 32
      nn.MaxPool2d(kernel_size=2, stride=2),

      # ---------- Block 2 ----------
      # 10 x 32 x 32 -> 10 x 32 x 32
      nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
      nn.ReLU(),
      # 10 x 32 x 32 -> 10 x 32 x 32
      nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
      nn.ReLU(),
      # 10 x 32 x 32 -> 10 x 16 x 16
      nn.MaxPool2d(kernel_size=2, stride=2),

      # ---------- Classifier ----------
      nn.Flatten(),                                   # 10*16*16 = 2560
      nn.Linear(hidden * 16 * 16, num_classes),       # softmax is inside CrossEntropyLoss
  )


def build_alexnet():
  # input: 3 x 227 x 227 (slide uses 227; a 224 input would break the 9216 flatten)
  return nn.Sequential(
      # ---------- Features ----------
      # 3 x 227 x 227 -> 96 x 55 x 55   (11x11, s=4, no padding)
      nn.Conv2d(3, 96, kernel_size=11, stride=4),
      nn.ReLU(inplace=True),
      # 96 x 55 x 55 -> 96 x 27 x 27
      nn.MaxPool2d(kernel_size=3, stride=2),

      # 96 x 27 x 27 -> 256 x 27 x 27   (5x5 same)
      nn.Conv2d(96, 256, kernel_size=5, padding=2),
      nn.ReLU(inplace=True),
      # 256 x 27 x 27 -> 256 x 13 x 13
      nn.MaxPool2d(kernel_size=3, stride=2),

      # 256 x 13 x 13 -> 384 x 13 x 13  (3x3 same)
      nn.Conv2d(256, 384, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
      # 384 x 13 x 13 -> 384 x 13 x 13
      nn.Conv2d(384, 384, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
      # 384 x 13 x 13 -> 256 x 13 x 13
      nn.Conv2d(384, 256, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
      # 256 x 13 x 13 -> 256 x 6 x 6
      nn.MaxPool2d(kernel_size=3, stride=2),

      # ---------- Classifier ----------
      nn.Flatten(),                          # 256*6*6 = 9216
      nn.Dropout(0.5),
      nn.Linear(256 * 6 * 6, 4096),
      nn.ReLU(inplace=True),
      nn.Dropout(0.5),
      nn.Linear(4096, 4096),
      nn.ReLU(inplace=True),
      nn.Linear(4096, num_classes),          # softmax is inside CrossEntropyLoss
  )


class ConvBNReLU6(nn.Sequential):
  """Conv -> BatchNorm -> ReLU6. groups=cin makes it a depthwise conv."""
  def __init__(self, cin, cout, k=3, s=1, groups=1):
    super().__init__(
        nn.Conv2d(cin, cout, k, s, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
  """expand (1x1) -> depthwise (3x3) -> project (1x1, linear). Skip if shapes match."""
  def __init__(self, cin, cout, stride, t):
    super().__init__()
    hidden = cin * t
    self.use_res = (stride == 1 and cin == cout)
    layers = []
    if t != 1:
      layers.append(ConvBNReLU6(cin, hidden, k=1))                 # expand
    layers += [
        ConvBNReLU6(hidden, hidden, k=3, s=stride, groups=hidden),  # depthwise
        nn.Conv2d(hidden, cout, 1, bias=False),                     # project (no ReLU)
        nn.BatchNorm2d(cout),
    ]
    self.block = nn.Sequential(*layers)

  def forward(self, x):
    return x + self.block(x) if self.use_res else self.block(x)


# t = expansion factor, c = output channels, n = repeats, s = stride of first block
CONFIG = [
    # t,  c,  n, s
    (1,  16, 1, 1),   # 112 x 112
    (6,  24, 2, 2),   # 56 x 56
    (6,  32, 3, 2),   # 28 x 28
    (6,  64, 4, 2),   # 14 x 14
    (6,  96, 3, 1),   # 14 x 14
    (6, 160, 3, 2),   # 7 x 7
    (6, 320, 1, 1),   # 7 x 7
]


def build_mobilenetv2():
  # input: 3 x 224 x 224
  # 3 x 224 x 224 -> 32 x 112 x 112
  layers = [ConvBNReLU6(3, 32, k=3, s=2)]
  cin = 32
  for t, c, n, s in CONFIG:
    for i in range(n):
      layers.append(InvertedResidual(cin, c, stride=s if i == 0 else 1, t=t))
      cin = c
  # 320 x 7 x 7 -> 1280 x 7 x 7
  layers.append(ConvBNReLU6(cin, 1280, k=1))

  return nn.Sequential(
      *layers,
      # ---------- Classifier ----------
      nn.AdaptiveAvgPool2d(1),                # 1280 x 7 x 7 -> 1280 x 1 x 1
      nn.Flatten(),                           # 1280
      nn.Dropout(0.2),
      nn.Linear(1280, num_classes),           # softmax is inside CrossEntropyLoss
  )


class BasicBlock(nn.Module):
  """Two 3x3 convs plus a skip connection: out = ReLU(F(x) + shortcut(x))."""
  def __init__(self, cin, cout, stride=1):
    super().__init__()
    self.conv1 = nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False)
    self.bn1 = nn.BatchNorm2d(cout)
    self.conv2 = nn.Conv2d(cout, cout, 3, 1, padding=1, bias=False)
    self.bn2 = nn.BatchNorm2d(cout)
    self.relu = nn.ReLU(inplace=True)
    # 1x1 conv on the skip path when the shape changes
    if stride != 1 or cin != cout:
      self.shortcut = nn.Sequential(
          nn.Conv2d(cin, cout, 1, stride, bias=False),
          nn.BatchNorm2d(cout),
      )
    else:
      self.shortcut = nn.Identity()

  def forward(self, x):
    out = self.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    return self.relu(out + self.shortcut(x))


def make_stage(cin, cout, n_blocks, stride):
  blocks = [BasicBlock(cin, cout, stride)]            # first block may downsample
  blocks += [BasicBlock(cout, cout) for _ in range(n_blocks - 1)]
  return nn.Sequential(*blocks)


def build_resnet18():
  # input: 3 x 224 x 224
  return nn.Sequential(
      # ---------- Stem ----------
      # 3 x 224 x 224 -> 64 x 112 x 112
      nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
      nn.BatchNorm2d(64),
      nn.ReLU(inplace=True),
      # 64 x 112 x 112 -> 64 x 56 x 56
      nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

      # ---------- Residual stages (2 blocks each) ----------
      make_stage(64, 64, 2, stride=1),       # 64  x 56 x 56
      make_stage(64, 128, 2, stride=2),      # 128 x 28 x 28
      make_stage(128, 256, 2, stride=2),     # 256 x 14 x 14
      make_stage(256, 512, 2, stride=2),     # 512 x 7 x 7

      # ---------- Classifier ----------
      nn.AdaptiveAvgPool2d(1),               # 512 x 7 x 7 -> 512 x 1 x 1
      nn.Flatten(),                          # 512
      nn.Linear(512, num_classes),           # softmax is inside CrossEntropyLoss
  )

BUILDERS = {
    "TinyVGG": build_tinyvgg,
    "AlexNet": build_alexnet,
    "MobileNetV2": build_mobilenetv2,
    "ResNet-18": build_resnet18,
}


# =============================================================================
# Loading and prediction
# =============================================================================
@st.cache_resource(show_spinner="Loading models...")
def load_models(weights_dir: str):
    models, infos, problems = {}, {}, []
    for name, build in BUILDERS.items():
        path = Path(weights_dir) / f"{name}.pth"
        if not path.exists():
            problems.append(f"{name}: {path} not found")
            continue
        try:
            model = build()
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
        except Exception as e:                       # wrong architecture, corrupt file, ...
            problems.append(f"{name}: could not load ({str(e)[:150]})")
            continue
        models[name] = model
        info_path = Path(weights_dir) / f"{name}_info.json"
        infos[name] = json.loads(info_path.read_text()) if info_path.exists() else {}
    return models, infos, problems


def to_native(img: Image.Image, px: int = NATIVE_PX) -> Image.Image:
    """Centre-crop to a square and resize to the 64x64 EuroSAT patch size."""
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    if side == px:
        return img
    method = Image.Resampling.BOX if side > px else Image.Resampling.BILINEAR
    return img.resize((px, px), method)


def preprocess(img64: Image.Image, size: int, mean, std) -> torch.Tensor:
    tf = T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return tf(img64).unsqueeze(0)


def analyze(img64, models, infos, selected):
    """Return {model name: (probabilities, milliseconds)} for one 64x64 patch."""
    out = {}
    for name in selected:
        info = infos.get(name, {})
        size = info.get("input_size", DEFAULT_SIZE[name])
        mean = info.get("normalisation_mean", IMAGENET_MEAN)
        std = info.get("normalisation_std", IMAGENET_STD)
        x = preprocess(img64, size, mean, std)
        t0 = time.perf_counter()
        with torch.inference_mode():
            probs = torch.softmax(models[name](x), dim=-1)[0].numpy()
        out[name] = (probs, (time.perf_counter() - t0) * 1000)
    return out


# =============================================================================
# Map capture
# =============================================================================
def patch_bbox(lat, lon, side_m):
    """West, south, east, north of a square patch of side_m metres centred on (lat, lon)."""
    half = side_m / 2.0
    dlat = half / 111_320.0
    dlon = half / (111_320.0 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def fetch_patch(source_key, lat, lon, side_m):
    """Download the imagery under (lat, lon) and return a 64x64 patch plus its bounding box."""
    west, south, east, north = patch_bbox(lat, lon, side_m)
    bbox = f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}"

    if SOURCES[source_key] == "eox":
        url = EOX_WMS
        params = {"service": "WMS", "version": "1.1.1", "request": "GetMap",
                  "layers": "s2cloudless-2020", "styles": "", "srs": "EPSG:4326",
                  "bbox": bbox, "width": FETCH_PX, "height": FETCH_PX, "format": "image/jpeg"}
    else:
        url = ESRI_EXPORT
        params = {"bbox": bbox, "bboxSR": 4326, "imageSR": 4326,
                  "size": f"{FETCH_PX},{FETCH_PX}", "format": "jpg", "f": "image"}

    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    if not resp.headers.get("Content-Type", "").startswith("image"):
        raise RuntimeError(f"The imagery server did not return an image: {resp.text[:200]}")

    big = Image.open(io.BytesIO(resp.content)).convert("RGB")
    if np.asarray(big).std() < 1.0:
        raise RuntimeError("The captured image is blank (no imagery for this location or zoom).")
    return to_native(big), (west, south, east, north)


def geocode(query):
    resp = requests.get("https://nominatim.openstreetmap.org/search",
                        params={"q": query, "format": "json", "limit": 1, "accept-language": "en"},
                        headers=HEADERS, timeout=15)
    resp.raise_for_status()
    hits = resp.json()
    if not hits:
        return None
    return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0]["display_name"]


def build_map(center, zoom, region):
    """Leaflet map locked inside the region's border (panning and zooming stop at the edge)."""
    cfg = REGIONS[region]
    south, west, north, east = cfg["bounds"]
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True,
                   min_lat=south, max_lat=north, min_lon=west, max_lon=east, max_bounds=True,
                   maxBoundsViscosity=1.0,                 # 1.0 = solid wall, no elastic drag past it
                   minZoom=cfg["min_zoom"], maxZoom=19)
    WmsTileLayer(url=EOX_WMS, layers="s2cloudless-2020_3857", fmt="image/jpeg", transparent=False,
                 version="1.1.1", name="Sentinel-2 cloudless 2020 (EOX)", attr=EOX_ATTR,
                 overlay=False, control=True, show=True).add_to(m)
    folium.TileLayer(tiles=ESRI_TILES, attr=ESRI_ATTR, name="Esri World Imagery",
                     overlay=False, max_zoom=19).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", overlay=False).add_to(m)
    folium.Rectangle(bounds=[[south, west], [north, east]], color="#ffb000", weight=2,
                     dash_array="8 6", fill=False, interactive=False).add_to(m)   # the visible border
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# =============================================================================
# Session state and callbacks
# =============================================================================
LATLON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*$")


def current_region():
    return st.session_state.get("region", FIRST_REGION)


def region_of(lat, lon):
    """Name of the region whose border contains the point, or None."""
    for name, cfg in REGIONS.items():
        south, west, north, east = cfg["bounds"]
        if south <= lat <= north and west <= lon <= east:
            return name
    return None


def set_square(lat, lon):
    """Move the capture square, keeping it inside the current region's border."""
    south, west, north, east = REGIONS[current_region()]["bounds"]
    st.session_state.sq = (min(max(lat, south), north), min(max(lon, west), east))


def goto(lat, lon, zoom=15):
    """Jump somewhere: move the square and rebuild the map there (new nav_id = fresh map component)."""
    set_square(lat, lon)
    st.session_state.view = {"center": [lat, lon], "zoom": zoom}
    st.session_state.nav_id = st.session_state.get("nav_id", 0) + 1
    st.session_state.last_click = None


def nudge(dn, de):
    """Move the square by half its own size (north/east = +1) and pan the map to follow it."""
    lat, lon = st.session_state.sq
    step_m = st.session_state.get("side_m", 640) / 2.0
    lat += dn * step_m / 111_320.0
    lon += de * step_m / (111_320.0 * math.cos(math.radians(lat)))
    set_square(lat, lon)
    lat, lon = st.session_state.sq
    st.session_state.view = {"center": [lat, lon], "zoom": st.session_state.view["zoom"]}


def on_search():
    query = st.session_state.get("search_text", "").strip()
    if not query:
        return
    try:
        m = LATLON.match(query)
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            label = f"{lat:.5f}, {lon:.5f}"
        else:
            hit = geocode(query)
            if hit is None:
                st.session_state.search_msg = f"No place found for '{query}'."
                return
            lat, lon, label = hit
    except Exception as e:
        st.session_state.search_msg = f"Search failed: {e}"
        return
    target = region_of(lat, lon)
    if target is None:
        st.session_state.search_msg = "That location is outside the two mapped regions (Europe and Cambodia)."
        return
    st.session_state.region = target          # switches region automatically if needed
    goto(lat, lon, 15)
    st.session_state.search_msg = f"Moved to {label}"


def preset_key(region):
    return f"preset_{list(REGIONS).index(region)}"


def on_preset():
    region = current_region()
    name = st.session_state.get(preset_key(region))
    presets = REGIONS[region]["presets"]
    if name in presets:
        goto(*presets[name], zoom=15)
        st.session_state.search_msg = ""


def on_region():
    goto(*REGIONS[current_region()]["default"], zoom=15)
    st.session_state.search_msg = ""


if "view" not in st.session_state:
    goto(*REGIONS[FIRST_REGION]["default"])
st.session_state.setdefault("capture", None)
st.session_state.setdefault("search_msg", "")
st.session_state.setdefault("last_click", None)


# =============================================================================
# Results display
# =============================================================================
def show_results(img64, results, infos, caption):
    names = list(results)
    top = {n: int(np.argmax(results[n][0])) for n in names}

    left, right = st.columns([1, 2.4])
    with left:
        st.image(img64.resize((256, 256), Image.Resampling.NEAREST), caption=caption)
        buf = io.BytesIO()
        img64.save(buf, format="PNG")
        st.download_button("Download the 64x64 patch", buf.getvalue(), "patch_64.png", "image/png")

    with right:
        votes = Counter(top.values())
        winner, n_win = votes.most_common(1)[0]
        msg = f"**{CLASS_NAMES[winner]}**: {n_win} of {len(names)} models agree"
        if n_win == len(names):
            st.success(msg)
        elif n_win > len(names) / 2:
            st.info(msg)
        else:
            st.warning(msg + " (models disagree, treat this patch as uncertain)")

        rows = []
        for n in names:
            probs, ms = results[n]
            order = np.argsort(probs)[::-1]
            test_acc = infos.get(n, {}).get("test_accuracy")
            rows.append({
                "Model": n,
                "Prediction": CLASS_NAMES[order[0]],
                "Confidence": f"{probs[order[0]] * 100:.1f}%",
                "Runner-up": f"{CLASS_NAMES[order[1]]} ({probs[order[1]] * 100:.1f}%)",
                "Time (ms)": f"{ms:.0f}",
                "Test accuracy (EuroSAT)": f"{test_acc * 100:.2f}%" if test_acc else "-",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.markdown("**Probability of each class**")
        prob_df = pd.DataFrame({n: results[n][0] for n in names}, index=CLASS_NAMES)
        st.dataframe(prob_df.style.format("{:.1%}").background_gradient(cmap="Blues", vmin=0, vmax=1))


# =============================================================================
# Page
# =============================================================================
st.title("🛰️ EuroSAT land-cover tester")
st.caption("Place the red capture square on the map, then capture it. All selected models "
           "classify the same 64x64 patch.")

with st.sidebar:
    st.header("Settings")
    weights_dir = st.text_input("Weights folder", "saved_models",
                                help="Folder containing TinyVGG.pth, AlexNet.pth, MobileNetV2.pth, ResNet-18.pth")
    models, infos, problems = load_models(weights_dir)
    for p in problems:
        st.warning(p)
    if not models:
        st.error("No models loaded. Put your .pth files in the folder above.")
        st.stop()

    selected = st.multiselect("Models to run", list(models), default=list(models))
    source_key = st.selectbox("Capture source", list(SOURCES))
    side_m = st.slider("Capture size (metres)", 320, 1920, 640, 160, key="side_m",
                       help="EuroSAT patches are 64 px at 10 m per pixel = 640 m on the ground. "
                            "Larger areas are averaged down to 64 px, so details are lost.")

    with st.expander("Loaded models"):
        for n, info in infos.items():
            size = info.get("input_size", DEFAULT_SIZE[n])
            params = info.get("parameters")
            st.write(f"**{n}**: input {size}x{size}" + (f", {params:,} parameters" if params else ""))

    st.caption("Models were trained on European Sentinel-2 imagery (EuroSAT). Expect weaker results "
               "elsewhere, on other sensors, or when the patch mixes several land types.")
    if current_region() != FIRST_REGION:
        st.warning("Cambodia is outside the EuroSAT training area (European Sentinel-2 imagery). "
                   "Treat results here as a domain-shift test, not as the models' accuracy.")
    if SOURCES[source_key] == "eox":
        st.caption(EOX_ATTR + ". Free for non-commercial use.")

tab_map, tab_upload = st.tabs(["🗺️ Map capture", "🖼️ Upload an image"])

# ------------------------------- Map tab -------------------------------------
with tab_map:
    region = st.radio("Region", list(REGIONS), horizontal=True, key="region", on_change=on_region,
                      help="The map is locked inside the region's dashed border. "
                           "Switch region to jump between Europe and Cambodia.")
    cfg = REGIONS[region]

    c1, c2 = st.columns([3, 2])
    c1.text_input("Search a place, or type 'lat, lon'", key="search_text", on_change=on_search,
                  placeholder="e.g. Siem Reap, Lake Garda, 13.41, 103.86 (press Enter)")
    c2.selectbox("Quick locations (approximate)", ["-"] + list(cfg["presets"]),
                 key=preset_key(region), on_change=on_preset)
    if st.session_state.search_msg:
        st.caption(st.session_state.search_msg)

    # ---- move the capture square: click the map, or nudge with the arrows
    lat, lon = st.session_state.sq
    a1, a2, a3, a4, a5 = st.columns([1, 1, 1, 1, 8])
    a1.button("⬅️", key="nudge_w", on_click=nudge, args=(0, -1), help="Move the square west")
    a2.button("⬆️", key="nudge_n", on_click=nudge, args=(1, 0), help="Move the square north")
    a3.button("⬇️", key="nudge_s", on_click=nudge, args=(-1, 0), help="Move the square south")
    a4.button("➡️", key="nudge_e", on_click=nudge, args=(0, 1), help="Move the square east")
    a5.caption("**Click the map** to put the square there, or use the arrows (each moves it half a square). "
               "Dragging the map only moves the view.")

    capture_clicked = st.button("📸 Capture map & analyze", type="primary", key="capture_btn")
    st.caption(f"Square centre: {lat:.5f}, {lon:.5f}  |  {side_m} m x {side_m} m")

    if capture_clicked:
        if not selected:
            st.error("Select at least one model in the sidebar.")
        else:
            try:
                with st.spinner("Capturing imagery..."):
                    img64, bbox = fetch_patch(source_key, lat, lon, side_m)
                with st.spinner("Running the models..."):
                    results = analyze(img64, models, infos, selected)
                st.session_state.capture = dict(img=img64, bbox=bbox, lat=lat, lon=lon,
                                                source=source_key, side_m=side_m, results=results)
            except Exception as e:
                st.error(f"Capture failed: {e}")

    # The capture square, drawn at its true size on the ground (clicks pass straight through it)
    overlay = folium.FeatureGroup(name="Capture square")
    w, s, e, n = patch_bbox(lat, lon, side_m)
    folium.Rectangle(bounds=[[s, w], [n, e]], color="#ff2d2d", weight=3, fill=True, fill_opacity=0.15,
                     interactive=False).add_to(overlay)
    folium.CircleMarker([lat, lon], radius=5, color="#ff2d2d", fill=True, fill_opacity=1,
                        interactive=False).add_to(overlay)

    # Only clicks are reported back, so panning and zooming never rerun the app.
    view = st.session_state.view
    fmap = build_map(view["center"], view["zoom"], region)
    map_out = st_folium(fmap, feature_group_to_add=overlay, center=view["center"], zoom=view["zoom"],
                        key=f"map_{list(REGIONS).index(region)}_{st.session_state.nav_id}",
                        height=540, use_container_width=True, returned_objects=["last_clicked"])
    st.caption("Zoom in to see the red square. The orange dashed line is the edge of the region.")

    click = (map_out or {}).get("last_clicked")
    if click:
        pt = (round(click["lat"], 6), round(click["lng"], 6))
        if pt != st.session_state.last_click:      # act on each click once
            st.session_state.last_click = pt
            set_square(*pt)
            st.rerun()

    cap = st.session_state.capture
    if cap:
        st.subheader("Result")
        show_results(cap["img"], cap["results"], infos,
                     f"{cap['lat']:.4f}, {cap['lon']:.4f} | {cap['side_m']} m")
    st.subheader("👥 Project Creators")
    cols = st.columns(5)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    creators = [
    {"name": "LY NUMLENG", "img": "bunleng.png"},
    {"name": "LY LAISRUN", "img": "me.png"},
    {"name": "METH SREYKA", "img": "ROEURN PHANNET.jpg"},
    {"name": "LY SEAVMING", "img": "e20230130.jpg"},
    {"name": "DUY NEMOL", "img": "nemol.png"},
    ]

    for col, creator in zip(cols, creators):
        with col:
            img_path = os.path.join(current_dir, creator["img"])
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True)
            else:
                st.warning(f"Not found: {creator['img']}")
            st.caption(f"**{creator['name']}**")

    st.divider()
    st.caption("Developed with Streamlit & PyTorch")

# ------------------------------- Upload tab ----------------------------------
with tab_upload:
    up = st.file_uploader("Upload a satellite image (PNG or JPG)", type=["png", "jpg", "jpeg"])
    if up is not None:
        if not selected:
            st.error("Select at least one model in the sidebar.")
        else:
            img64 = to_native(Image.open(up))
            st.caption("The image is centre-cropped to a square and resized to 64x64, "
                       "the size of an EuroSAT patch, before reaching the models.")
            show_results(img64, analyze(img64, models, infos, selected), infos, "Uploaded image (64x64)")
    st.subheader("👥 Project Creators")
    cols = st.columns(5)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    creators = [
    {"name": "LY NUMLENG", "img": "bunleng.png"},
    {"name": "LY LAISRUN", "img": "me.png"},
    {"name": "METH SREYKA", "img": "ROEURN PHANNET.jpg"},
    {"name": "LY SEAVMING", "img": "e20230130.jpg"},
    {"name": "DUY NEMOL", "img": "nemol.png"},
    ]

    for col, creator in zip(cols, creators):
        with col:
            img_path = os.path.join(current_dir, creator["img"])
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True)
            else:
                st.warning(f"Not found: {creator['img']}")
            st.caption(f"**{creator['name']}**")

    st.divider()
    st.caption("Developed with Streamlit & PyTorch")