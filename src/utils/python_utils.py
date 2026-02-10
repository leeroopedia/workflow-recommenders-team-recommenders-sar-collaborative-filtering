"""Mathematical utility functions for the SAR algorithm.

Provides similarity metrics (Jaccard, cosine, lift, etc.), exponential decay,
top-k scoring, and rescaling operations used by the SAR model.
"""

import logging
from typing import Optional, Tuple

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


def exponential_decay(
    value: np.ndarray, max_val: float, half_life: float
) -> np.ndarray:
    """Compute exponential decay factor.

    Values greater than `max_val` will be set to 1.

    Args:
        value: Values to calculate decay factor for.
        max_val: Value at which decay factor will be 1.
        half_life: Value at which decay factor will be 0.5.

    Returns:
        Decay factors in range (0, 1].
    """
    return np.minimum(1.0, np.power(0.5, (max_val - value) / half_life))


def _get_row_and_column_matrix(
    array: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Expand a 1D array into row and column matrices for broadcasting."""
    row_matrix = np.expand_dims(array, axis=0)
    column_matrix = np.expand_dims(array, axis=1)
    return row_matrix, column_matrix


def jaccard(cooccurrence: np.ndarray) -> np.ndarray:
    """Jaccard similarity from a co-occurrence matrix.

    Jaccard is a compromise between co-occurrence (favours popularity)
    and lift (favours serendipity).

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Jaccard similarity matrix.
    """
    diag_rows, diag_cols = _get_row_and_column_matrix(cooccurrence.diagonal())
    with np.errstate(invalid="ignore", divide="ignore"):
        result = cooccurrence / (diag_rows + diag_cols - cooccurrence)
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def lift(cooccurrence: np.ndarray) -> np.ndarray:
    """Lift similarity from a co-occurrence matrix.

    Lift favours discoverability and serendipity over popularity.

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Lift similarity matrix.
    """
    diag_rows, diag_cols = _get_row_and_column_matrix(cooccurrence.diagonal())
    with np.errstate(invalid="ignore", divide="ignore"):
        result = cooccurrence / (diag_rows * diag_cols)
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def mutual_information(cooccurrence: np.ndarray) -> np.ndarray:
    """Mutual information similarity from a co-occurrence matrix.

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Mutual information matrix.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.log2(cooccurrence.shape[0] * lift(cooccurrence))
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def lexicographers_mutual_information(cooccurrence: np.ndarray) -> np.ndarray:
    """Lexicographers mutual information (corrects MI bias for low-frequency items).

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Lexicographers MI matrix.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        result = cooccurrence * mutual_information(cooccurrence)
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def cosine_similarity(cooccurrence: np.ndarray) -> np.ndarray:
    """Cosine similarity from a co-occurrence matrix.

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Cosine similarity matrix.
    """
    diag_rows, diag_cols = _get_row_and_column_matrix(cooccurrence.diagonal())
    with np.errstate(invalid="ignore", divide="ignore"):
        result = cooccurrence / np.sqrt(diag_rows * diag_cols)
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def inclusion_index(cooccurrence: np.ndarray) -> np.ndarray:
    """Inclusion index similarity from a co-occurrence matrix.

    Args:
        cooccurrence: Symmetric item co-occurrence matrix.

    Returns:
        Inclusion index matrix.
    """
    diag_rows, diag_cols = _get_row_and_column_matrix(cooccurrence.diagonal())
    with np.errstate(invalid="ignore", divide="ignore"):
        result = cooccurrence / np.minimum(diag_rows, diag_cols)
    return np.array(result) if isinstance(result, np.ndarray) else result.toarray()


def get_top_k_scored_items(
    scores: np.ndarray, top_k: int, sort_top_k: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract top-K items from a user-item score matrix.

    Args:
        scores: Score matrix of shape (users, items).
        top_k: Number of top items to extract per user.
        sort_top_k: Whether to sort results by score descending.

    Returns:
        Tuple of (top_item_indices, top_item_scores), each of shape (users, k).
    """
    if isinstance(scores, sparse.spmatrix):
        scores = scores.todense()

    if scores.shape[1] < top_k:
        logger.warning(
            "Number of items is less than top_k, limiting top_k to number of items"
        )
    k = min(top_k, scores.shape[1])

    test_user_idx = np.arange(scores.shape[0])[:, None]

    top_items = np.argpartition(scores, -k, axis=1)[:, -k:]
    top_scores = scores[test_user_idx, top_items]

    if sort_top_k:
        sort_ind = np.argsort(-top_scores)
        top_items = top_items[test_user_idx, sort_ind]
        top_scores = top_scores[test_user_idx, sort_ind]

    return np.array(top_items), np.array(top_scores)


def rescale(
    data: np.ndarray,
    new_min: float = 0,
    new_max: float = 1,
    data_min: Optional[float] = None,
    data_max: Optional[float] = None,
) -> np.ndarray:
    """Rescale data to [new_min, new_max] range.

    Args:
        data: Input array.
        new_min: Target minimum value.
        new_max: Target maximum value.
        data_min: Override for data minimum (inferred if None).
        data_max: Override for data maximum (inferred if None).

    Returns:
        Rescaled array.
    """
    data_min = data.min() if data_min is None else data_min
    data_max = data.max() if data_max is None else data_max
    return (data - data_min) / (data_max - data_min) * (new_max - new_min) + new_min
