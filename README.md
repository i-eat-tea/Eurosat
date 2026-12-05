# EuroSAT Land-Cover Tester

A Streamlit app for trying out four CNNs trained on the [EuroSAT](https://github.com/phelber/EuroSAT) dataset on **real satellite imagery**. Place a capture square on a map, press one button, and TinyVGG, AlexNet, MobileNetV2 and ResNet-18 each classify that patch. You see every model's prediction, confidence and full class probabilities side by side, plus whether the models agree.

Two regions are built in: **Europe** (the area EuroSAT was collected from) and **Cambodia** (a deliberate out-of-region test of how well the models generalise).

---

## Features

- **Real map**, locked inside a visible region border so you can't scroll off into the rest of the world.
- **Movable capture square** drawn at its true ground size (640 m by default). Click the map to move it, nudge it with arrow buttons, or jump to a place name, `lat, lon` pair, or preset.
- **One-click capture and analysis** of the square with all four models.
- **Consensus banner** ("3 of 4 models agree: Forest"), a results table, and a per-class probability heatmap.
- **Two imagery sources**: Sentinel-2 cloudless (same kind of data the models were trained on) or Esri World Imagery (high resolution).
- **Upload tab** to classify your own image.
- **Panning and zooming never refresh the app**; only clicks and buttons do.

---

## Project layout

```
eurosat_app/
├── app.py                 the whole app
├── requirements.txt
├── README.md
└── saved_models/          your trained weights (create this folder)
    ├── TinyVGG.pth
    ├── AlexNet.pth
    ├── MobileNetV2.pth
    ├── ResNet-18.pth
    └── *_info.json        optional, one per model (see below)
```

---

## Setup

You need Python 3.10 or newer.

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install the dependencies
pip install -r requirements.txt

# 3. put your weight files in ./saved_models

# 4. run
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. An internet connection is required, because the map tiles and the captured imagery come from online services.

> **Running in Google Colab?** Streamlit can't be opened directly from a Colab cell. Run the app on your own computer, or expose it with a tunnel such as `cloudflared` or `ngrok`.

### Getting the weights

The app expects the files produced by the training notebook's **Save the Models** step. In Colab, download them with:

```python
import shutil
from google.colab import files
shutil.make_archive('saved_models', 'zip', 'saved_models')
files.download('saved_models.zip')
```

Unzip into `eurosat_app/saved_models/`. A different folder can be set in the sidebar (**Weights folder**).

### Weight files and optional info files

| File | Required | Content |
|---|---|---|
| `<Model>.pth` | yes | The model's `state_dict`, saved with `torch.save(model.state_dict(), path)` |
| `<Model>_info.json` | no | Used for: `input_size`, `normalisation_mean`, `normalisation_std`, `test_accuracy`, `parameters` |

Without an info file the app falls back to the defaults used in training (below) and simply leaves out the test-accuracy column. Models whose file is missing or fails to load are skipped with a warning in the sidebar; the rest still run.

| Model | Default input size |
|---|---|
| TinyVGG | 64 × 64 |
| AlexNet | 227 × 227 |
| MobileNetV2 | 224 × 224 |
| ResNet-18 | 224 × 224 |

The architectures in `app.py` are copied from the training notebook, so the weights load without key mismatches. If you change an architecture in the notebook, make the same change in `app.py`.

---

## How to use it

1. **Pick a region** (Europe or Cambodia). The map is locked inside the orange dashed border.
2. **Find a spot.** Pan and zoom the map, search for a place (for example `Siem Reap`), type coordinates (`13.41, 103.86`), or choose a **Quick location**. Searching in the other region switches region automatically.
3. **Place the red square.**
   - Click the map to put the square there.
   - Or use ⬅️ ⬆️ ⬇️ ➡️ to nudge it by half a square. The map follows.
   - Zoom in to see the square. It is the exact area that will be captured.
4. **Press 📸 Capture map & analyze.**
5. **Read the results:** the captured 64 × 64 patch, the consensus banner, the model table, and the probability heatmap. The patch can be downloaded as a PNG.

### Sidebar settings

| Setting | What it does |
|---|---|
| Weights folder | Where the `.pth` files are read from (default `saved_models`) |
| Models to run | Choose which of the loaded models take part |
| Capture source | **Sentinel-2 cloudless 2020** (default) or **Esri World Imagery** |
| Capture size (metres) | Side of the square, 320 to 1920 m in steps of 160. Default **640 m** |

The map's base layer (Sentinel-2, Esri, OpenStreetMap) is changed with the layer control at the top right of the map. This only changes what you *see*. What gets *captured* is set by **Capture source** in the sidebar.

---

## How a capture works

```
red square (e.g. 640 m x 640 m)
        |
        v   download the imagery under the square at 256 x 256 px
        |
        v   average 4 x 4 pixels into 1 -> 64 x 64 patch   (EuroSAT patch size)
        |
        v   per model: resize to its input size (64 / 227 / 224), normalise
        |
        v   forward pass -> softmax -> 10 class probabilities
```

- **Why 640 m?** EuroSAT patches are 64 pixels at 10 m per pixel, which is 640 m on the ground. Using the same ground size keeps the models looking at the scale they were trained on. Bigger squares are averaged down to 64 px and lose detail.
- **Normalisation** uses ImageNet mean and standard deviation, the same as in training.
- **Classes** (alphabetical, as `ImageFolder` orders them): AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake.

---

## Regions

| Region | Border (south, west, north, east) | Purpose |
|---|---|---|
| Europe (EuroSAT training area) | 34.0°N, 11.0°W, 71.5°N, 45.0°E | Imagery like the training data |
| Cambodia (outside the training area) | 9.8°N, 101.8°E, 15.0°N, 108.0°E | Domain-shift test |

The borders are hard limits for panning, and the square cannot be moved outside them. The quick-location coordinates are **approximate starting points**: nudge the square if a patch lands on the wrong land type.

---

## Limitations

- **Domain shift.** The models learned from European Sentinel-2 images. Rice paddies, tropical forest, floating villages and Khmer rooftops look different, so results in Cambodia show how well the models generalise, not how accurate they are. Wrong answers there are expected and informative.
- **One label per patch.** EuroSAT patches are labelled as a single class. A real 640 m square often mixes several land types, so low confidence or disagreement between models is normal.
- **Imagery date.** The Sentinel-2 layer is a cloud-free **2020** mosaic. Anything built or cleared since then is not shown.
- **Resolution.** Esri imagery is much sharper than the 10 m Sentinel-2 the models saw. If Esri gives odd answers, switch to Sentinel-2.
- **No dragging of the square.** The map component does not report drags back to Streamlit, so the square moves by click, arrows, or search.
- **Square size is approximate.** Metres are converted to degrees with a spherical approximation, which is accurate to about 0.1% at these sizes.
- **CPU inference.** The models run on the CPU, which is plenty for single patches.

---

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| "No models loaded" | The weights folder is wrong or empty. Check the path in the sidebar and the file names (`TinyVGG.pth`, `AlexNet.pth`, `MobileNetV2.pth`, `ResNet-18.pth`) |
| Warning "could not load" for a model | The `.pth` does not match the architecture in `app.py` (for example a different number of classes or a modified model) |
| "Capture failed" | No internet, or the imagery server is busy. Try again, or switch the capture source |
| "The captured image is blank" | The source has no imagery at that spot or zoom. Move the square or change the source |
| Map tiles do not appear | Check your connection. Try another base layer in the layer control |
| Place search says "Search failed" | The free geocoder (OpenStreetMap Nominatim) is rate-limited. Wait a moment, or type `lat, lon` instead |
| Square not visible | Zoom in. At low zoom 640 m is smaller than a pixel |

---

## Customising

All settings are near the top of `app.py`:

- **Regions and borders:** edit `REGIONS` (`bounds` is south, west, north, east; `min_zoom` limits zooming out).
- **Quick locations:** edit `EUROPE_PRESETS` and `CAMBODIA_PRESETS`.
- **Class names:** edit `CLASS_NAMES` if your classes or their order differ.
- **Capture size range:** edit the slider in the sidebar block.
- **Another region:** add an entry to `REGIONS` with its own bounds, default point and presets.

---

## Data sources, licences and attribution

| Service | Used for | Terms |
|---|---|---|
| [Sentinel-2 cloudless](https://s2maps.eu) by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2020) | Default map layer and capture source | Free for **non-commercial** use with attribution |
| Esri World Imagery | Optional map layer and capture source | Subject to Esri's terms of use; fine for a demo, check before wider use |
| OpenStreetMap | Optional map layer | © OpenStreetMap contributors |
| OpenStreetMap Nominatim | Place search | Light, interactive use only; follow the [usage policy](https://operations.osmfoundation.org/policies/nominatim/) |

The app shows attribution on the map and, when Sentinel-2 is the capture source, in the sidebar. Keep it if you share screenshots or deploy the app.

---

## Credits

- EuroSAT dataset: Helber, Bischke, Dengel, Borth, *"EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification"*.
- Models: TinyVGG, AlexNet, MobileNetV2 and ResNet-18, trained from scratch in the project notebook (`Group_5_updated.ipynb`).