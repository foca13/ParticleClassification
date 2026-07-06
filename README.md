# trajan

Classification of particle types from single-particle tracking (SPT) data using convolutional and graph neural networks.

Particles are represented as spatiotemporal graphs where nodes correspond to detections and edges to candidate temporal links. Several model architectures are supported: from classical machine learning baselines up to end-to-end CNN+GNN models that jointly learn from particle appearance (image crops) and motion (trajectory graph).

## Installation

1. Clone the repository and install in editable mode:

```bash
git clone https://github.com/<your-username>/trajan.git
cd trajan
conda create -n rocs python=3.12
conda activate rocs
pip install -e .
```

For notebook support:

```bash
pip install -e ".[notebooks]"
```

2. Install PyTorch separately, choosing the build for your hardware
   (torch and torchvision are intentionally NOT in pyproject.toml,
   because the correct build is machine-specific):

   | Hardware | Command |
   |----------|---------|
   | NVIDIA Blackwell (RTX 50-series, sm_120) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
   | NVIDIA older (RTX 20/30/40-series) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` |
   | Apple Silicon (M-series) | `pip install torch torchvision` |
   | Intel Mac / CPU-only | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |

3. Verify the GPU works:
```bash
   python -c "import torch; print(torch.__version__); print(torch.zeros(1).cuda())"
```

> **Note:** Always run scripts from the repository root.

## Requirements

- Python ≥ 3.10
- PyTorch 2.2.2
- See `pyproject.toml` for the full dependency list

## Data

Place your data in the `data/` directory (not tracked by git). The expected input is an `.npz` file containing video crops and track metadata (see `trajan/video_crops.py` for the format). Raw tracks can also be loaded from TrackMate-style `.xml` files.

### Track XML format

The interactive tools (`spt_viewer.py`, `spt_predictor.py`) expect tracks exported from **TrackMate** (Fiji/ImageJ). The root element must be `<Tracks>` with `<particle>` children, each containing `<detection t="…" x="…" y="…" z="…"/>` elements whose coordinates are in physical units (µm). See `data/cytoplasmic/ROCS_example/Tracks.xml` for a concrete example.

### Pixel spacing

The viewer and predictor convert physical track coordinates (µm) to pixel coordinates using the pixel spacing of the image. This is read from the `.tif` file in the following order of priority:

1. **`imagej_metadata["spacing"]`** — set this in Fiji via *Image › Properties* before saving. This is the recommended and most reliable source.
2. **TIFF `XResolution` tag** — if `spacing` is absent, the pixel size is inferred from the `XResolution` tag written by Fiji when the image is calibrated. This works as long as the tag unit matches the track coordinate unit (typically µm).
3. **Hard-coded fallback** — if neither source is available, a default of `0.036 µm/pixel` is used and a warning is shown in the status bar.

> **Tip:** To ensure the spacing is embedded, open your image in Fiji, set *Image › Properties › Pixel width/height* to the correct µm value, and re-save as TIFF.

## Project structure

```
trajan/
├── trajan/                    # Core library
│   ├── custom_models/
│   │   ├── cnn.py             # SingleCropCNN backbone
│   │   ├── magik.py           # MagikMPM graph model, ImageGraphConv (e2e)
│   │   ├── late_fusion.py     # LateFusionMPM (separate CNN + GNN branches)
│   │   ├── classifier.py      # VideoGraphClassifier (Lightning wrapper)
│   │   └── gcn.py             # GCN variants
│   ├── data.py                # TracksDataFrame — data loading and splitting
│   ├── dataset.py             # PyG datasets (velocity, position, cnn_embed)
│   ├── evaluation.py          # Eval callbacks and metrics
│   ├── features.py            # Classical feature extraction
│   ├── graph.py               # Graph builders (velocity / position)
│   ├── trainer.py             # Main training entry point
│   ├── transforms.py          # Data augmentation (flip, rotate)
│   ├── video_crops.py         # Video crop utilities
│   └── visualization.py       # Plotting helpers
├── scripts/
│   ├── train.py               # Train any GNN model from a YAML config
│   ├── train_cnn.py           # Train CNN (crop-level or trajectory-level)
│   ├── train_classical.py     # Train Random Forest and SVM baselines
│   ├── train_all_splits.py    # Run full 8-split cross-validation
│   ├── train_all_data.py      # Train CNN + e2e_pretrained on full dataset
│   ├── train_all_data_val.py  # Same with 25 % validation split
│   ├── eval_cnn_embed.py      # Evaluate a cnn_embed model
│   ├── eval_cnn_majority.py   # Evaluate CNN with majority voting
│   ├── optimize.py            # Optuna hyperparameter search
│   ├── spt_viewer.py          # Interactive .tif + XML track viewer
│   └── spt_predictor.py       # Real-time per-particle classifier (GUI)
├── configs/                   # YAML configuration files
├── notebooks/                 # Exploratory analysis notebooks
└── data/                      # Local data (gitignored)
```

## Models

| Mode | Script | Description |
|---|---|---|
| `graph` | `train.py` | GNN on trajectory graph only (position or velocity nodes) |
| `cnn_embed` | `train.py` | GNN with frozen CNN embeddings as node features |
| `video` | `train.py` | End-to-end CNN+GNN trained jointly |
| `video` (pretrained) | `train.py` | End-to-end with pretrained CNN backbone |
| `crop` | `train_cnn.py` | CNN trained on individual particle crops |
| `trajectory` | `train_cnn.py` | CNN trained on full trajectory crop sequences |
| — | `train_classical.py` | Random Forest and SVM on hand-crafted features |

## Usage

**Single training run:**

```bash
python scripts/train.py --config configs/cnn_embed.yaml
python scripts/train_cnn.py --config configs/cnn.yaml
```

**8-split cross-validation (all models):**

```bash
python scripts/train_all_splits.py
```

Resume or run a subset:

```bash
# From split 3, all models
python scripts/train_all_splits.py --from-split 3

# Splits 1–6, CNN-embed position only
python scripts/train_all_splits.py --from-model position --to-model position --to-split 6

# Resume from e2e_pretrained on split 5
python scripts/train_all_splits.py --from-split 5 --from-model e2e_pretrained
```

**Full-dataset training:**

```bash
python scripts/train_all_data.py          # CNN → e2e_pretrained, no validation
python scripts/train_all_data_val.py      # CNN → cnn_embed_velocity, 25 % val split
```

**Resume from checkpoint:**

```bash
python scripts/train.py --config configs/cnn_embed.yaml --resume path/to/last.ckpt
```

**Interactive viewer and predictor:**

```bash
python scripts/spt_viewer.py      # Browse .tif video + XML tracks
python scripts/spt_predictor.py   # Load a trained model and classify particles in real time
```

## Configuration

All training runs are controlled by YAML config files. See `configs/base.yaml` for annotated defaults. Key fields:

```yaml
data:
  video_path: data/cytoplasmic/video_crops/video_crops_20.npz
  mode: cnn_embed          # graph | cnn_embed | video | crop | trajectory
  val_size: 0.0            # 0.0 = no validation split

graph:
  node_features: velocity  # velocity | position
  max_frame_gap: 3
  Dt_range: [30, 120]

model:
  encoder_dimension: 96
  num_blocks: 4
  num_classes: 3

training:
  num_epochs: 40
  early_stopping:
    monitor: val_loss      # or train_loss / null
    patience: 10
  best_model: best         # best (val loss) | last
```

## License

MIT
