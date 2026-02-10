#!/usr/bin/env python3
"""Train a SAR collaborative filtering model and generate recommendations.

Runs the full pipeline: data loading, splitting, model training,
recommendation generation, and evaluation.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --size 1m --top-k 20 --similarity jaccard
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.movielens import load_pandas_df
from src.data.splitters import python_stratified_split
from src.models.sar import SARSingleNode
from src.evaluation.metrics import (
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
    mae,
)
from src.utils.timer import Timer
from src.utils.constants import DEFAULT_HEADER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SAR collaborative filtering model on MovieLens data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--size",
        type=str,
        default=None,
        help='MovieLens dataset size: "100k", "1m", "10m", "20m"',
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of items to recommend per user (default: 10)",
    )
    parser.add_argument(
        "--similarity",
        type=str,
        default=None,
        help="Similarity metric: jaccard, cosine, lift, cooccurrence, etc.",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=None,
        help="Train/test split ratio (default: 0.75)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Local path to cache downloaded data",
    )
    args = parser.parse_args()

    # Load config with CLI overrides
    config_path = args.config
    if config_path is None:
        default_config = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_config.exists():
            config_path = str(default_config)

    if config_path:
        logger.info("Loading config from %s", config_path)
        cfg = load_config(config_path)
    else:
        cfg = {}

    # Resolve parameters (CLI > config > defaults)
    data_cfg = cfg.get("data", {})
    split_cfg = cfg.get("splitting", {})
    model_cfg = cfg.get("model", {})
    reco_cfg = cfg.get("recommendation", {})
    eval_cfg = cfg.get("evaluation", {})
    col_cfg = cfg.get("columns", {})

    size = args.size or data_cfg.get("size", "100k")
    top_k = args.top_k or reco_cfg.get("top_k", 10)
    similarity = args.similarity or model_cfg.get("similarity_type", "jaccard")
    ratio = args.ratio or split_cfg.get("ratio", 0.75)
    cache_path = args.cache_path or data_cfg.get("local_cache_path")
    seed = split_cfg.get("seed", 42)
    remove_seen = reco_cfg.get("remove_seen", True)
    eval_k = eval_cfg.get("k", 10)

    col_user = col_cfg.get("user", "userID")
    col_item = col_cfg.get("item", "itemID")
    col_rating = col_cfg.get("rating", "rating")
    col_timestamp = col_cfg.get("timestamp", "timestamp")
    col_prediction = col_cfg.get("prediction", "prediction")

    header = (col_user, col_item, col_rating, col_timestamp)

    logger.info("=" * 60)
    logger.info("SAR Collaborative Filtering Pipeline")
    logger.info("=" * 60)
    logger.info("Dataset: MovieLens-%s", size)
    logger.info("Similarity: %s", similarity)
    logger.info("Top-K: %d", top_k)
    logger.info("Split ratio: %.2f", ratio)
    logger.info("")

    # ----------------------------------------------------------------
    # Step 1: Data Loading
    # ----------------------------------------------------------------
    logger.info("Step 1/6: Loading MovieLens-%s dataset...", size)
    with Timer() as t_load:
        df = load_pandas_df(
            size=size,
            header=list(header),
            local_cache_path=cache_path,
        )
        df[col_rating] = df[col_rating].astype("float32")
    logger.info(
        "  Loaded %d ratings from %d users and %d items (%.2fs)",
        len(df),
        df[col_user].nunique(),
        df[col_item].nunique(),
        t_load.interval,
    )

    # ----------------------------------------------------------------
    # Step 2: Data Splitting
    # ----------------------------------------------------------------
    logger.info("Step 2/6: Splitting data (ratio=%.2f)...", ratio)
    with Timer() as t_split:
        train, test = python_stratified_split(
            df,
            ratio=ratio,
            min_rating=split_cfg.get("min_rating", 1),
            filter_by=split_cfg.get("filter_by", "user"),
            col_user=col_user,
            col_item=col_item,
            seed=seed,
        )
    logger.info(
        "  Train: %d ratings, Test: %d ratings (%.2fs)",
        len(train),
        len(test),
        t_split.interval,
    )

    # ----------------------------------------------------------------
    # Step 3: Model Configuration
    # ----------------------------------------------------------------
    logger.info("Step 3/6: Configuring SAR model...")
    model = SARSingleNode(
        col_user=col_user,
        col_item=col_item,
        col_rating=col_rating,
        col_timestamp=col_timestamp,
        col_prediction=col_prediction,
        similarity_type=similarity,
        time_decay_coefficient=model_cfg.get("time_decay_coefficient", 30),
        timedecay_formula=model_cfg.get("timedecay_formula", False),
        threshold=model_cfg.get("threshold", 1),
        normalize=model_cfg.get("normalize", False),
    )
    logger.info("  Model configured with %s similarity", similarity)

    # ----------------------------------------------------------------
    # Step 4: Model Training
    # ----------------------------------------------------------------
    logger.info("Step 4/6: Training SAR model...")
    with Timer() as t_train:
        model.fit(train)
    logger.info("  Training complete (%.2fs)", t_train.interval)

    # ----------------------------------------------------------------
    # Step 5: Recommendation Generation
    # ----------------------------------------------------------------
    logger.info(
        "Step 5/6: Generating top-%d recommendations (remove_seen=%s)...",
        top_k,
        remove_seen,
    )
    with Timer() as t_reco:
        top_k_df = model.recommend_k_items(
            test, top_k=top_k, remove_seen=remove_seen
        )
    logger.info(
        "  Generated %d recommendations (%.2fs)", len(top_k_df), t_reco.interval
    )

    # Also generate rating predictions for RMSE/MAE
    with Timer() as t_pred:
        pred_df = model.predict(test)
    logger.info(
        "  Generated %d rating predictions (%.2fs)", len(pred_df), t_pred.interval
    )

    # ----------------------------------------------------------------
    # Step 6: Evaluation
    # ----------------------------------------------------------------
    logger.info("Step 6/6: Computing evaluation metrics (k=%d)...", eval_k)
    with Timer() as t_eval:
        eval_map = map_at_k(test, top_k_df, col_user=col_user, col_item=col_item,
                            col_prediction=col_prediction, k=eval_k)
        eval_ndcg = ndcg_at_k(test, top_k_df, col_user=col_user, col_item=col_item,
                              col_rating=col_rating, col_prediction=col_prediction,
                              k=eval_k)
        eval_precision = precision_at_k(test, top_k_df, col_user=col_user,
                                        col_item=col_item,
                                        col_prediction=col_prediction, k=eval_k)
        eval_recall = recall_at_k(test, top_k_df, col_user=col_user,
                                  col_item=col_item, col_prediction=col_prediction,
                                  k=eval_k)
        eval_rmse = rmse(test, pred_df, col_user=col_user, col_item=col_item,
                         col_rating=col_rating, col_prediction=col_prediction)
        eval_mae = mae(test, pred_df, col_user=col_user, col_item=col_item,
                       col_rating=col_rating, col_prediction=col_prediction)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Results")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Ranking Metrics (k=%d):", eval_k)
    logger.info("  MAP:          %.6f", eval_map)
    logger.info("  NDCG@%d:      %.6f", eval_k, eval_ndcg)
    logger.info("  Precision@%d: %.6f", eval_k, eval_precision)
    logger.info("  Recall@%d:    %.6f", eval_k, eval_recall)
    logger.info("")
    logger.info("Rating Metrics:")
    logger.info("  RMSE:         %.6f", eval_rmse)
    logger.info("  MAE:          %.6f", eval_mae)
    logger.info("")
    logger.info("Timing:")
    logger.info("  Data loading:   %.2fs", t_load.interval)
    logger.info("  Data splitting: %.2fs", t_split.interval)
    logger.info("  Training:       %.2fs", t_train.interval)
    logger.info("  Recommendation: %.2fs", t_reco.interval)
    logger.info("  Evaluation:     %.2fs", t_eval.interval)
    logger.info("")
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
