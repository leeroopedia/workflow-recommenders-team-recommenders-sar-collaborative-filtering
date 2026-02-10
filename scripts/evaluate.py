#!/usr/bin/env python3
"""Evaluate a SAR model with different parameter configurations.

Runs the pipeline with multiple similarity types or top-k values
and produces a comparison table.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --size 1m --top-k 5 10 20
    python scripts/evaluate.py --similarities jaccard cosine lift
"""

import argparse
import logging
import sys
from pathlib import Path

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_experiment(
    train, test, similarity_type, top_k, col_user, col_item, col_rating,
    col_timestamp, col_prediction,
) -> dict:
    """Run a single SAR experiment and return metrics."""
    model = SARSingleNode(
        col_user=col_user,
        col_item=col_item,
        col_rating=col_rating,
        col_timestamp=col_timestamp,
        col_prediction=col_prediction,
        similarity_type=similarity_type,
    )

    with Timer() as t_train:
        model.fit(train)

    with Timer() as t_reco:
        top_k_df = model.recommend_k_items(test, top_k=top_k, remove_seen=True)

    pred_df = model.predict(test)

    return {
        "similarity": similarity_type,
        "top_k": top_k,
        "MAP": map_at_k(test, top_k_df, col_user=col_user, col_item=col_item,
                        col_prediction=col_prediction, k=top_k),
        "NDCG@k": ndcg_at_k(test, top_k_df, col_user=col_user, col_item=col_item,
                             col_rating=col_rating, col_prediction=col_prediction,
                             k=top_k),
        "Precision@k": precision_at_k(test, top_k_df, col_user=col_user,
                                       col_item=col_item,
                                       col_prediction=col_prediction, k=top_k),
        "Recall@k": recall_at_k(test, top_k_df, col_user=col_user,
                                 col_item=col_item, col_prediction=col_prediction,
                                 k=top_k),
        "RMSE": rmse(test, pred_df, col_user=col_user, col_item=col_item,
                      col_rating=col_rating, col_prediction=col_prediction),
        "MAE": mae(test, pred_df, col_user=col_user, col_item=col_item,
                    col_rating=col_rating, col_prediction=col_prediction),
        "train_time": t_train.interval,
        "reco_time": t_reco.interval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SAR across different configurations.",
    )
    parser.add_argument("--size", type=str, default="100k",
                        help="MovieLens dataset size")
    parser.add_argument("--top-k", type=int, nargs="+", default=[10],
                        help="Top-k values to evaluate")
    parser.add_argument("--similarities", type=str, nargs="+",
                        default=["jaccard", "cosine", "lift"],
                        help="Similarity metrics to compare")
    parser.add_argument("--ratio", type=float, default=0.75,
                        help="Train/test split ratio")
    args = parser.parse_args()

    col_user = "userID"
    col_item = "itemID"
    col_rating = "rating"
    col_timestamp = "timestamp"
    col_prediction = "prediction"
    header = [col_user, col_item, col_rating, col_timestamp]

    logger.info("Loading MovieLens-%s...", args.size)
    df = load_pandas_df(size=args.size, header=header)
    df[col_rating] = df[col_rating].astype("float32")

    logger.info("Splitting data (ratio=%.2f)...", args.ratio)
    train, test = python_stratified_split(
        df, ratio=args.ratio, col_user=col_user, col_item=col_item, seed=42,
    )
    logger.info("Train: %d, Test: %d", len(train), len(test))

    results = []
    for sim in args.similarities:
        for k in args.top_k:
            logger.info("Running: similarity=%s, top_k=%d", sim, k)
            result = run_experiment(
                train, test, sim, k,
                col_user, col_item, col_rating, col_timestamp, col_prediction,
            )
            results.append(result)
            logger.info(
                "  MAP=%.4f  NDCG@%d=%.4f  P@%d=%.4f  R@%d=%.4f  RMSE=%.4f",
                result["MAP"], k, result["NDCG@k"], k, result["Precision@k"],
                k, result["Recall@k"], result["RMSE"],
            )

    # Print summary table
    print("\n" + "=" * 100)
    print("Evaluation Results Summary")
    print("=" * 100)
    header_fmt = "{:<12} {:>5} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>10} {:>10}"
    print(header_fmt.format(
        "Similarity", "Top-K", "MAP", "NDCG@k", "Prec@k", "Rec@k",
        "RMSE", "MAE", "Train(s)", "Reco(s)",
    ))
    print("-" * 100)
    for r in results:
        print(header_fmt.format(
            r["similarity"], r["top_k"],
            f'{r["MAP"]:.4f}', f'{r["NDCG@k"]:.4f}',
            f'{r["Precision@k"]:.4f}', f'{r["Recall@k"]:.4f}',
            f'{r["RMSE"]:.4f}', f'{r["MAE"]:.4f}',
            f'{r["train_time"]:.2f}', f'{r["reco_time"]:.2f}',
        ))
    print("=" * 100)


if __name__ == "__main__":
    main()
