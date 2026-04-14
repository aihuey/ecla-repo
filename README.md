# MultiHeadGAT: Semi-Supervised Node Classification

Multi-head Graph Attention Network with contrastive learning for semi-supervised node classification on citation networks and Amazon co-purchase graphs.

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training

Train a model on any supported dataset:

```bash
python scripts/train.py --dataset Cora
python scripts/train.py --dataset CiteSeer
python scripts/train.py --dataset Photo
python scripts/train.py --dataset Coauthor_CS
```

Configuration is auto-loaded from `configs/<dataset>.yaml`. Hyperparameters can be tuned by editing the corresponding config file.

### Evaluation

Evaluate saved embeddings (without re-training):

```bash
python scripts/evaluate.py --dataset Cora
```

## Project Structure

```
ECLA/
├── configs/          # YAML config files (one per dataset)
├── core/             # Core modules
│   ├── data.py       # Dataset loading, splits, seed setup
│   ├── loss.py       # Multi-head contrastive loss
│   ├── propagate.py # Positive/negative sample selection (Katz + feature similarity)
│   └── trainer.py    # Training loop and evaluation
├── models/
│   └── gat.py       # MultiHeadGAT model
├── scripts/
│   ├── train.py     # Training entry point
│   └── evaluate.py  # Evaluation entry point
├── outputs/         # Training outputs (embeddings, checkpoints, logs)
└── data/            # Graph datasets
```

## Supported Datasets

| Dataset | Type | Nodes | Edges | Classes |
|---------|------|-------|-------|---------|
| Cora | Citation | 2,708 | 5,429 | 7 |
| CiteSeer | Citation | 3,327 | 4,732 | 6 |
| Photo | Amazon | 7,650 | 119,081 | 8 |
| Coauthor_CS | Co-authorship | 18,333 | 81,894 | 15 |

## Architecture

- **Model**: Multi-head GAT with configurable layers and attention heads
- **Loss**: InfoNCE-style contrastive loss across attention heads, with fusion of structural (Katz similarity) and feature (cosine) similarity for positive/negative sample weighting
- **Evaluation**: LogisticRegression on learned embeddings with varying label budgets (1/2/3/4/20 labels per class)
