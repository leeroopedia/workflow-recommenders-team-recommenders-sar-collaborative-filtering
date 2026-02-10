"""Evaluation metrics for recommendation quality assessment.

Includes both rating metrics (RMSE, MAE) and ranking metrics (MAP, NDCG@k,
Precision@k, Recall@k) for evaluating recommendation system performance.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    explained_variance_score,
)

from src.utils.constants import (
    DEFAULT_USER_COL,
    DEFAULT_ITEM_COL,
    DEFAULT_RATING_COL,
    DEFAULT_PREDICTION_COL,
    DEFAULT_K,
    DEFAULT_THRESHOLD,
)


# ---------------------------------------------------------------------------
# Rating metrics
# ---------------------------------------------------------------------------

def _merge_rating_true_pred(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge ground-truth and predicted DataFrames and return aligned arrays."""
    suffixes = ["_true", "_pred"]
    merged = pd.merge(
        rating_true, rating_pred, on=[col_user, col_item], suffixes=suffixes
    )
    r_col = col_rating + suffixes[0] if col_rating in rating_pred.columns else col_rating
    p_col = col_prediction + suffixes[1] if col_prediction in rating_true.columns else col_prediction
    return merged[r_col].values, merged[p_col].values


def rmse(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
) -> float:
    """Root Mean Squared Error between true and predicted ratings.

    Args:
        rating_true: Ground-truth ratings with no duplicate (user, item) pairs.
        rating_pred: Predicted ratings with no duplicate (user, item) pairs.
        col_user: User column name.
        col_item: Item column name.
        col_rating: Rating column name.
        col_prediction: Prediction column name.

    Returns:
        RMSE value (lower is better).
    """
    y_true, y_pred = _merge_rating_true_pred(
        rating_true, rating_pred, col_user, col_item, col_rating, col_prediction
    )
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
) -> float:
    """Mean Absolute Error between true and predicted ratings.

    Args:
        rating_true: Ground-truth ratings.
        rating_pred: Predicted ratings.
        col_user: User column name.
        col_item: Item column name.
        col_rating: Rating column name.
        col_prediction: Prediction column name.

    Returns:
        MAE value (lower is better).
    """
    y_true, y_pred = _merge_rating_true_pred(
        rating_true, rating_pred, col_user, col_item, col_rating, col_prediction
    )
    return float(mean_absolute_error(y_true, y_pred))


def rsquared(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
) -> float:
    """R-squared score (coefficient of determination).

    Args:
        rating_true: Ground-truth ratings.
        rating_pred: Predicted ratings.

    Returns:
        R-squared value (higher is better, max=1).
    """
    y_true, y_pred = _merge_rating_true_pred(
        rating_true, rating_pred, col_user, col_item, col_rating, col_prediction
    )
    return float(r2_score(y_true, y_pred))


def exp_var(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
) -> float:
    """Explained variance score.

    Args:
        rating_true: Ground-truth ratings.
        rating_pred: Predicted ratings.

    Returns:
        Explained variance (higher is better, max=1).
    """
    y_true, y_pred = _merge_rating_true_pred(
        rating_true, rating_pred, col_user, col_item, col_rating, col_prediction
    )
    return float(explained_variance_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def _get_top_k_items(
    dataframe: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_rating: str = DEFAULT_RATING_COL,
    k: Optional[int] = DEFAULT_K,
) -> pd.DataFrame:
    """Get top-k items per user, ranked by score."""
    if k is None:
        top_k_items = dataframe
    else:
        top_k_items = (
            dataframe.sort_values([col_user, col_rating], ascending=[True, False])
            .groupby(col_user, as_index=False)
            .head(k)
            .reset_index(drop=True)
        )
    top_k_items["rank"] = top_k_items.groupby(col_user, sort=False).cumcount() + 1
    return top_k_items


def _merge_ranking_true_pred(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str,
    col_item: str,
    col_prediction: str,
    relevancy_method: str,
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Compute ranking hits between true and predicted items."""
    common_users = set(rating_true[col_user]).intersection(set(rating_pred[col_user]))
    rating_true_common = rating_true[rating_true[col_user].isin(common_users)]
    rating_pred_common = rating_pred[rating_pred[col_user].isin(common_users)]
    n_users = len(common_users)

    if relevancy_method == "top_k":
        top_k = k
    elif relevancy_method == "by_threshold":
        top_k = threshold
    elif relevancy_method is None:
        top_k = None
    else:
        raise NotImplementedError("Invalid relevancy_method")

    df_hit = _get_top_k_items(
        dataframe=rating_pred_common,
        col_user=col_user,
        col_rating=col_prediction,
        k=top_k,
    )
    df_hit = pd.merge(df_hit, rating_true_common, on=[col_user, col_item])[
        [col_user, col_item, "rank"]
    ]

    df_hit_count = pd.merge(
        df_hit.groupby(col_user, as_index=False)[col_user].agg(hit="count"),
        rating_true_common.groupby(col_user, as_index=False)[col_user].agg(
            actual="count"
        ),
        on=col_user,
    )

    return df_hit, df_hit_count, n_users


def precision_at_k(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
    relevancy_method: str = "top_k",
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    **_,
) -> float:
    """Precision at K — fraction of top-k recommendations that are relevant.

    Args:
        rating_true: Ground-truth interactions.
        rating_pred: Predicted recommendations with scores.
        k: Top-k cutoff.

    Returns:
        Precision@k averaged over users (0 to 1).
    """
    df_hit, df_hit_count, n_users = _merge_ranking_true_pred(
        rating_true, rating_pred, col_user, col_item, col_prediction,
        relevancy_method, k, threshold,
    )
    if df_hit.shape[0] == 0:
        return 0.0
    return float((df_hit_count["hit"] / k).sum() / n_users)


def recall_at_k(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
    relevancy_method: str = "top_k",
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    **_,
) -> float:
    """Recall at K — fraction of relevant items captured in top-k.

    Args:
        rating_true: Ground-truth interactions.
        rating_pred: Predicted recommendations with scores.
        k: Top-k cutoff.

    Returns:
        Recall@k averaged over users (0 to 1).
    """
    df_hit, df_hit_count, n_users = _merge_ranking_true_pred(
        rating_true, rating_pred, col_user, col_item, col_prediction,
        relevancy_method, k, threshold,
    )
    if df_hit.shape[0] == 0:
        return 0.0
    return float((df_hit_count["hit"] / df_hit_count["actual"]).sum() / n_users)


def ndcg_at_k(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_rating: str = DEFAULT_RATING_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
    relevancy_method: str = "top_k",
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    score_type: str = "binary",
    discfun_type: str = "loge",
    **_,
) -> float:
    """Normalized Discounted Cumulative Gain at K.

    Measures ranking quality accounting for the position of relevant items.

    Args:
        rating_true: Ground-truth interactions.
        rating_pred: Predicted recommendations with scores.
        k: Top-k cutoff.
        score_type: Relevance scoring — "binary", "raw", or "exp".
        discfun_type: Discount function — "loge" or "log2".

    Returns:
        NDCG@k averaged over users (0 to 1).
    """
    df_hit, _, _ = _merge_ranking_true_pred(
        rating_true, rating_pred, col_user, col_item, col_prediction,
        relevancy_method, k, threshold,
    )
    if df_hit.shape[0] == 0:
        return 0.0

    df_dcg = df_hit.merge(rating_pred, on=[col_user, col_item]).merge(
        rating_true, on=[col_user, col_item], how="outer", suffixes=("_left", None)
    )

    if score_type == "binary":
        df_dcg["rel"] = 1
    elif score_type == "raw":
        df_dcg["rel"] = df_dcg[col_rating]
    elif score_type == "exp":
        df_dcg["rel"] = 2 ** df_dcg[col_rating] - 1
    else:
        raise ValueError("score_type must be one of 'binary', 'raw', 'exp'")

    discfun = np.log if discfun_type == "loge" else np.log2
    if discfun_type not in ("loge", "log2"):
        raise ValueError("discfun_type must be one of 'loge', 'log2'")

    df_dcg["dcg"] = df_dcg["rel"] / discfun(1 + df_dcg["rank"])

    df_idcg = df_dcg.sort_values([col_user, col_rating], ascending=False)
    df_idcg["irank"] = df_idcg.groupby(col_user, as_index=False, sort=False)[
        col_rating
    ].rank("first", ascending=False)
    df_idcg["idcg"] = df_idcg["rel"] / discfun(1 + df_idcg["irank"])

    df_user = df_dcg.groupby(col_user, as_index=False, sort=False).agg({"dcg": "sum"})
    df_user = df_user.merge(
        df_idcg.groupby(col_user, as_index=False, sort=False)
        .head(k)
        .groupby(col_user, as_index=False, sort=False)
        .agg({"idcg": "sum"}),
        on=col_user,
    )
    df_user["ndcg"] = df_user["dcg"] / df_user["idcg"]
    return float(df_user["ndcg"].mean())


def _get_reciprocal_rank(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
    relevancy_method: str = "top_k",
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[Optional[pd.DataFrame], int]:
    """Compute reciprocal rank per user."""
    df_hit, df_hit_count, n_users = _merge_ranking_true_pred(
        rating_true, rating_pred, col_user, col_item, col_prediction,
        relevancy_method, k, threshold,
    )
    if df_hit.shape[0] == 0:
        return None, n_users

    df_hit_sorted = df_hit.copy()
    df_hit_sorted["rr"] = (
        df_hit_sorted.groupby(col_user).cumcount() + 1
    ) / df_hit_sorted["rank"]
    df_hit_sorted = df_hit_sorted.groupby(col_user).agg({"rr": "sum"}).reset_index()
    return pd.merge(df_hit_sorted, df_hit_count, on=col_user), n_users


def map_at_k(
    rating_true: pd.DataFrame,
    rating_pred: pd.DataFrame,
    col_user: str = DEFAULT_USER_COL,
    col_item: str = DEFAULT_ITEM_COL,
    col_prediction: str = DEFAULT_PREDICTION_COL,
    relevancy_method: str = "top_k",
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    **_,
) -> float:
    """Mean Average Precision for top-k recommendations.

    Measures the quality of ranking by computing precision at each recall point.

    Args:
        rating_true: Ground-truth interactions.
        rating_pred: Predicted recommendations.
        k: Top-k cutoff.

    Returns:
        MAP value averaged over users (0 to 1).
    """
    df_merge, n_users = _get_reciprocal_rank(
        rating_true, rating_pred, col_user, col_item, col_prediction,
        relevancy_method, k, threshold,
    )
    if df_merge is None:
        return 0.0
    return float((df_merge["rr"] / df_merge["actual"]).sum() / n_users)
