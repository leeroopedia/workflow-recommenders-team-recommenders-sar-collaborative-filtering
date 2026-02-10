# SAR Collaborative Filtering

> End-to-end recommendation pipeline using Simple Algorithm for Recommendation (SAR) on MovieLens data.

## Overview

### What is this?

This project implements a complete recommendation system using SAR (Simple Algorithm for Recommendation), a similarity-based collaborative filtering algorithm developed by Microsoft. Given a history of user-item interactions (like movie ratings), SAR learns which items tend to appear together and uses that knowledge to suggest new items each user is likely to enjoy.

### Why use this?

Building a recommendation system from scratch typically involves stitching together data loading, preprocessing, model training, prediction generation, and evaluation code. This project provides a clean, runnable pipeline that handles all of those steps with sensible defaults. SAR itself runs on a single CPU without requiring GPUs or distributed infrastructure, making it practical for prototyping and benchmarking.

### When to use this?

Use this workflow when you have user-item interaction data (ratings, clicks, purchases) and want to generate personalized top-K item recommendations. SAR is a strong choice when:

- You need a fast baseline that runs on a single machine
- Interpretability matters (similarity-based, not a black box)
- You're benchmarking more complex models and need a reference point
- You want to prototype quickly before investing in GPU-based models

**Example use cases:**

- Movie recommendation from rating histories
- Product recommendation from purchase or browsing data
- Content recommendation from implicit feedback signals

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-recommenders-team-recommenders-sar-collaborative-filtering.git
cd workflow-recommenders-team-recommenders-sar-collaborative-filtering
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with default settings (MovieLens-100K, Jaccard similarity)
python scripts/train.py

# Use a specific dataset size and similarity metric
python scripts/train.py --size 1m --similarity cosine --top-k 20

# Compare multiple similarity metrics
python scripts/evaluate.py --similarities jaccard cosine lift
```

---

## Project Structure

```
workflow-recommenders-team-recommenders-sar-collaborative-filtering/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml           # Default hyperparameters and pipeline settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── movielens.py       # MovieLens dataset download and loading
│   │   ├── splitters.py       # Stratified train/test splitting
│   │   └── download_utils.py  # File download and caching utilities
│   ├── models/
│   │   ├── __init__.py
│   │   └── sar.py             # SAR algorithm implementation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py         # Ranking and rating evaluation metrics
│   └── utils/
│       ├── __init__.py
│       ├── constants.py       # Standard column names and defaults
│       ├── timer.py           # Execution timing utility
│       └── python_utils.py    # Similarity functions and math helpers
├── scripts/
│   ├── train.py               # Main training and evaluation entry point
│   └── evaluate.py            # Multi-configuration comparison script
└── tests/
    ├── __init__.py
    └── test_sar.py            # Unit tests for SAR model
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data handling, model logic, evaluation metrics, and shared utilities. Entry-point scripts in `scripts/` orchestrate the pipeline, while `config/` externalizes parameters for easy experimentation. This separation makes it straightforward to swap datasets, modify the model, or add new metrics independently.

---

## Configuration

All pipeline parameters can be set via `config/default.yaml` or overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.size` | MovieLens dataset variant | `"100k"` |
| `splitting.ratio` | Train/test split ratio | `0.75` |
| `splitting.seed` | Random seed for reproducibility | `42` |
| `model.similarity_type` | Item similarity metric | `"jaccard"` |
| `model.timedecay_formula` | Enable time-decay weighting | `false` |
| `model.threshold` | Minimum co-occurrence count | `1` |
| `model.normalize` | Scale predictions to rating range | `false` |
| `recommendation.top_k` | Items to recommend per user | `10` |
| `recommendation.remove_seen` | Exclude training items | `true` |
| `evaluation.k` | Top-K cutoff for ranking metrics | `10` |

### Similarity Types

| Metric | Description |
|--------|-------------|
| `jaccard` | Balance between popularity and serendipity (recommended default) |
| `cosine` | Angle-based similarity between item vectors |
| `lift` | Favours serendipity and discovery of niche items |
| `cooccurrence` | Raw co-occurrence counts (favours popular items) |
| `mutual information` | Information-theoretic measure |
| `inclusion index` | Overlap-based similarity |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline executes six steps:

1. **Data Loading** — Downloads the MovieLens dataset and loads it into a pandas DataFrame
2. **Data Splitting** — Splits into train/test using stratified sampling (every user appears in both sets)
3. **Model Configuration** — Initializes SAR with the chosen similarity metric and parameters
4. **Model Training** — Computes user-affinity and item-similarity matrices from training data
5. **Recommendation Generation** — Produces top-K ranked items per user
6. **Evaluation** — Computes ranking metrics (MAP, NDCG, Precision, Recall) and rating metrics (RMSE, MAE)

### Advanced Options

```bash
# Use time-decay weighting (more recent interactions count more)
# Edit config/default.yaml:
#   model.timedecay_formula: true
#   model.time_decay_coefficient: 30

# Run with a larger dataset
python scripts/train.py --size 1m --cache-path ./data

# Compare configurations side by side
python scripts/evaluate.py --size 100k --similarities jaccard cosine lift --top-k 5 10 20
```

### Programmatic Usage

```python
from src.data import load_pandas_df, python_stratified_split
from src.models import SARSingleNode
from src.evaluation import precision_at_k, ndcg_at_k

# Load data
df = load_pandas_df(size="100k")
train, test = python_stratified_split(df, ratio=0.75)

# Train model
model = SARSingleNode(similarity_type="jaccard")
model.fit(train)

# Generate recommendations
top_k = model.recommend_k_items(test, top_k=10, remove_seen=True)

# Evaluate
print(f"Precision@10: {precision_at_k(test, top_k, k=10):.4f}")
print(f"NDCG@10:      {ndcg_at_k(test, top_k, k=10):.4f}")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints and follows PEP 8 conventions.

---

## References

- [Microsoft Recommenders Repository](https://github.com/recommenders-team/recommenders) — Original SAR implementation and notebook examples
- [SAR Algorithm Documentation](https://github.com/recommenders-team/recommenders/blob/main/examples/02_model_collaborative_filtering/sar_deep_dive.ipynb) — Detailed algorithm walkthrough
- [MovieLens Datasets](https://grouplens.org/datasets/movielens/) — Source data from GroupLens Research

---

## License

MIT License. Based on the [Microsoft Recommenders](https://github.com/recommenders-team/recommenders) project.
