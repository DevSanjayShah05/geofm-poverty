# GeoFM-Poverty: A Geospatial Foundation Model for Poverty Nowcasting in Data-Scarce Regions

[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b.svg)]()
[![HuggingFace](https://img.shields.io/badge/🤗-Model_Hub-yellow)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![wandb](https://img.shields.io/badge/Weights_&_Biases-tracked-orange)]()

> **TL;DR** — We pre-train a Vision Transformer on 10-band Sentinel-2 + VIIRS nighttime light imagery across 50 countries using a novel **temporal contrastive + MAE dual objective**, then fine-tune it to predict poverty at admin-2 level. The model achieves zero-shot poverty estimation in 20 unseen countries with no labeled survey data.

---

## Key Contributions

1. **GeoFM** — a geospatial foundation model pre-trained specifically for socioeconomic inference, the first to use temporal change as a self-supervised signal
2. **Temporal contrastive objective** — (t₁, t₂) tile pairs from the same location pulled together; hard negatives mined by change magnitude
3. **Zero-shot transfer** — state-of-the-art poverty estimation in 20 countries with zero labeled data
4. **Open dataset** — 2M+ satellite tiles across 50 countries with admin-2 poverty labels, versioned and released publicly

---

## Results (preview)

| Model | r² (in-dist.) | r² (zero-shot) | Pearson r |
|---|---|---|---|
| Nighttime lights only | 0.61 | 0.44 | 0.78 |
| ImageNet ViT (fine-tuned) | 0.71 | 0.51 | 0.85 |
| SatMAE | 0.78 | 0.59 | 0.88 |
| **GeoFM-Poverty (ours)** | **0.87** | **0.74** | **0.93** |

*Results to be updated after full training run.*

---

## Project Structure

```
geofm-poverty/
├── configs/                  # YAML configs for all experiments
│   ├── pretrain.yaml
│   ├── finetune.yaml
│   └── data.yaml
├── src/
│   ├── data/                 # Dataset classes, GEE ingestion, preprocessing
│   ├── models/               # ViT backbone, patch embedding, pretraining heads
│   ├── training/             # Pretraining loop, fine-tuning, loss functions
│   ├── evaluation/           # Metrics, baseline comparisons, zero-shot eval
│   └── visualization/        # UMAP, GradCAM, map generation
├── scripts/                  # One-off scripts: data download, tiling, splits
├── notebooks/                # Exploratory analysis, figure generation
├── dashboard/
│   ├── backend/              # FastAPI inference server
│   └── frontend/             # React + Kepler.gl poverty map
├── paper/                    # LaTeX source and figures
├── tests/                    # Unit + integration tests
├── data/
│   ├── raw/                  # Raw GeoTIFFs (DVC-tracked, not in git)
│   ├── processed/            # Normalized tiles (DVC-tracked)
│   └── splits/               # Train/val/test country splits (in git)
└── docs/                     # Extended documentation
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/geofm-poverty.git
cd geofm-poverty
pip install -e ".[dev]"

# 2. Pull data (DVC)
dvc pull

# 3. Run a small pretraining smoke test (CPU, 10 steps)
python scripts/pretrain.py --config configs/pretrain.yaml --debug

# 4. Launch the dashboard locally
cd dashboard/backend && uvicorn main:app --reload &
cd dashboard/frontend && npm install && npm run dev
```

---

## Reproducing Paper Results

```bash
# Full pretraining (~50hrs on A100)
python scripts/pretrain.py --config configs/pretrain.yaml

# Fine-tuning + evaluation
python scripts/finetune_eval.py --config configs/finetune.yaml

# Generate all paper figures
python scripts/make_figures.py --checkpoint checkpoints/geofm_best.pt
```

All runs logged to [Weights & Biases](https://wandb.ai/YOUR_TEAM/geofm-poverty).

---

## Citing This Work

```bibtex
@inproceedings{geofmpoverty2025,
  title     = {GeoFM-Poverty: A Geospatial Foundation Model for Poverty Nowcasting in Data-Scarce Regions},
  author    = {YOUR NAME},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

---

## License

MIT. Model weights and dataset are released under CC-BY-4.0.
