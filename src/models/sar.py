"""Simple Algorithm for Recommendation (SAR) — single-node implementation.

SAR is a fast, scalable, adaptive algorithm for personalized recommendations
based on user transaction history. It works by:

1. Estimating user affinity for items (user-item interaction matrix).
2. Estimating item-item similarity (from co-occurrence patterns).
3. Combining the two to score and rank candidate items per user.

Reference:
    https://github.com/recommenders-team/recommenders
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.constants import (
    DEFAULT_USER_COL,
    DEFAULT_ITEM_COL,
    DEFAULT_RATING_COL,
    DEFAULT_TIMESTAMP_COL,
    DEFAULT_PREDICTION_COL,
)
from src.utils.python_utils import (
    cosine_similarity,
    inclusion_index,
    jaccard,
    lexicographers_mutual_information,
    lift,
    mutual_information,
    exponential_decay,
    get_top_k_scored_items,
    rescale,
)

SIM_COOCCUR = "cooccurrence"
SIM_COSINE = "cosine"
SIM_INCLUSION_INDEX = "inclusion index"
SIM_JACCARD = "jaccard"
SIM_LEXICOGRAPHERS_MUTUAL_INFORMATION = "lexicographers mutual information"
SIM_LIFT = "lift"
SIM_MUTUAL_INFORMATION = "mutual information"

logger = logging.getLogger(__name__)


class SARSingleNode:
    """Simple Algorithm for Recommendation (SAR) for single-node execution.

    SAR recommends items similar to those a user has already demonstrated
    affinity toward.  It computes item-item similarity from co-occurrence
    patterns and multiplies it with user-item affinity to produce scores.

    Args:
        col_user: User ID column name.
        col_item: Item ID column name.
        col_rating: Rating column name.
        col_timestamp: Timestamp column name.
        col_prediction: Prediction column name.
        similarity_type: Similarity metric — one of "cooccurrence", "cosine",
            "inclusion index", "jaccard", "lexicographers mutual information",
            "lift", "mutual information".
        time_decay_coefficient: Days until ratings decay by half.
        time_now: Reference time for decay. If None, uses the latest timestamp.
        timedecay_formula: Whether to apply time-decay weighting.
        threshold: Co-occurrence threshold (pairs below this are zeroed out).
        normalize: Normalize predictions to the original rating scale.
    """

    def __init__(
        self,
        col_user: str = DEFAULT_USER_COL,
        col_item: str = DEFAULT_ITEM_COL,
        col_rating: str = DEFAULT_RATING_COL,
        col_timestamp: str = DEFAULT_TIMESTAMP_COL,
        col_prediction: str = DEFAULT_PREDICTION_COL,
        similarity_type: str = SIM_JACCARD,
        time_decay_coefficient: float = 30,
        time_now: Optional[int] = None,
        timedecay_formula: bool = False,
        threshold: int = 1,
        normalize: bool = False,
    ) -> None:
        self.col_rating = col_rating
        self.col_item = col_item
        self.col_user = col_user
        self.col_timestamp = col_timestamp
        self.col_prediction = col_prediction

        available_similarity_types = [
            SIM_COOCCUR, SIM_COSINE, SIM_INCLUSION_INDEX, SIM_JACCARD,
            SIM_LIFT, SIM_MUTUAL_INFORMATION, SIM_LEXICOGRAPHERS_MUTUAL_INFORMATION,
        ]
        if similarity_type not in available_similarity_types:
            raise ValueError(
                f'Similarity type must be one of {available_similarity_types}'
            )
        self.similarity_type = similarity_type
        self.time_decay_half_life = time_decay_coefficient * 24 * 60 * 60
        self.time_decay_flag = timedecay_formula
        self.time_now = time_now

        if threshold <= 0:
            raise ValueError("Threshold cannot be < 1")
        self.threshold = threshold

        self.normalize = normalize
        self.col_unity_rating = "_unity_rating"
        self.unity_user_affinity: Optional[sparse.csr_matrix] = None

        self.col_item_id = "_indexed_items"
        self.col_user_id = "_indexed_users"

        self.n_users: Optional[int] = None
        self.n_items: Optional[int] = None
        self.rating_min: Optional[float] = None
        self.rating_max: Optional[float] = None

        self.user2index: Optional[Dict] = None
        self.item2index: Optional[Dict] = None
        self.index2item: Optional[Dict] = None
        self.index2user: Optional[Dict] = None

        self.user_affinity: Optional[sparse.csr_matrix] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.item_frequencies: Optional[np.ndarray] = None
        self.user_frequencies: Optional[np.ndarray] = None

    def compute_affinity_matrix(
        self, df: pd.DataFrame, rating_col: str
    ) -> sparse.csr_matrix:
        """Build user-item affinity matrix from indexed data.

        Args:
            df: DataFrame with indexed user/item columns and a rating column.
            rating_col: Name of the column to use as affinity weights.

        Returns:
            Sparse CSR matrix of shape (n_users, n_items).
        """
        return sparse.coo_matrix(
            (df[rating_col], (df[self.col_user_id], df[self.col_item_id])),
            shape=(self.n_users, self.n_items),
        ).tocsr()

    def compute_time_decay(
        self, df: pd.DataFrame, decay_column: str
    ) -> pd.DataFrame:
        """Apply exponential time decay to a column.

        Args:
            df: DataFrame with timestamp and the target column.
            decay_column: Column to apply decay to.

        Returns:
            Grouped and summed DataFrame after decay.
        """
        if self.time_now is None:
            self.time_now = df[self.col_timestamp].max()

        df[decay_column] *= exponential_decay(
            value=df[self.col_timestamp],
            max_val=self.time_now,
            half_life=self.time_decay_half_life,
        )
        return df.groupby([self.col_user, self.col_item]).sum().reset_index()

    def compute_cooccurrence_matrix(self, df: pd.DataFrame) -> sparse.spmatrix:
        """Compute item-item co-occurrence matrix C = U^T * U.

        Args:
            df: Indexed DataFrame with user/item columns.

        Returns:
            Sparse co-occurrence matrix of shape (n_items, n_items).
        """
        user_item_hits = sparse.coo_matrix(
            (np.repeat(1, df.shape[0]), (df[self.col_user_id], df[self.col_item_id])),
            shape=(self.n_users, self.n_items),
        ).tocsr()

        item_cooccurrence = user_item_hits.transpose().dot(user_item_hits)
        item_cooccurrence = item_cooccurrence.multiply(
            item_cooccurrence >= self.threshold
        )
        return item_cooccurrence.astype(df[self.col_rating].dtype)

    def set_index(self, df: pd.DataFrame) -> None:
        """Create continuous index mappings for users and items.

        Args:
            df: DataFrame containing user and item columns.
        """
        self.index2item = dict(enumerate(df[self.col_item].unique()))
        self.index2user = dict(enumerate(df[self.col_user].unique()))
        self.item2index = {v: k for k, v in self.index2item.items()}
        self.user2index = {v: k for k, v in self.index2user.items()}
        self.n_users = len(self.user2index)
        self.n_items = len(self.index2item)

    def fit(self, df: pd.DataFrame) -> None:
        """Train the SAR model on user-item interaction data.

        Computes the user-affinity matrix, item co-occurrence matrix, and
        item similarity matrix using the configured similarity metric.

        Args:
            df: User-item-rating DataFrame. Must not contain duplicates.

        Raises:
            ValueError: If duplicates are found in the required columns.
            TypeError: If the rating column is not numeric.
        """
        select_columns = [self.col_user, self.col_item, self.col_rating]
        if self.time_decay_flag:
            select_columns += [self.col_timestamp]

        if df[select_columns].duplicated().any():
            raise ValueError("There should not be duplicates in the dataframe")

        if self.index2item is None:
            self.set_index(df)

        logger.info("Collecting user affinity matrix")
        if not np.issubdtype(df[self.col_rating].dtype, np.number):
            raise TypeError("Rating column data type must be numeric")

        temp_df = df[select_columns].copy()

        if self.time_decay_flag:
            logger.info("Calculating time-decayed affinities")
            temp_df = self.compute_time_decay(df=temp_df, decay_column=self.col_rating)

        logger.info("Creating index columns")
        temp_df.loc[:, self.col_item_id] = temp_df[self.col_item].apply(
            lambda item: self.item2index.get(item, np.NaN)
        )
        temp_df.loc[:, self.col_user_id] = temp_df[self.col_user].apply(
            lambda user: self.user2index.get(user, np.NaN)
        )

        if self.normalize:
            self.rating_min = temp_df[self.col_rating].min()
            self.rating_max = temp_df[self.col_rating].max()
            logger.info("Calculating normalization factors")
            temp_df[self.col_unity_rating] = 1.0
            if self.time_decay_flag:
                temp_df = self.compute_time_decay(
                    df=temp_df, decay_column=self.col_unity_rating
                )
            self.unity_user_affinity = self.compute_affinity_matrix(
                df=temp_df, rating_col=self.col_unity_rating
            )

        logger.info("Building user affinity sparse matrix")
        self.user_affinity = self.compute_affinity_matrix(
            df=temp_df, rating_col=self.col_rating
        )

        logger.info("Calculating item co-occurrence")
        item_cooccurrence = self.compute_cooccurrence_matrix(df=temp_df)
        del temp_df

        self.item_frequencies = item_cooccurrence.diagonal()

        logger.info("Calculating item similarity")
        similarity_fn = {
            SIM_COOCCUR: lambda c: c,
            SIM_COSINE: cosine_similarity,
            SIM_INCLUSION_INDEX: inclusion_index,
            SIM_JACCARD: jaccard,
            SIM_LEXICOGRAPHERS_MUTUAL_INFORMATION: lexicographers_mutual_information,
            SIM_LIFT: lift,
            SIM_MUTUAL_INFORMATION: mutual_information,
        }

        fn = similarity_fn.get(self.similarity_type)
        if fn is None:
            raise ValueError(f"Unknown similarity type: {self.similarity_type}")

        self.item_similarity = fn(item_cooccurrence)
        del item_cooccurrence
        logger.info("Done training")

    def score(self, test: pd.DataFrame, remove_seen: bool = False) -> np.ndarray:
        """Score all items for users in the test set.

        Args:
            test: DataFrame with a user column identifying who to score.
            remove_seen: If True, set scores of training items to -inf.

        Returns:
            Score matrix of shape (n_test_users, n_items).

        Raises:
            ValueError: If test contains users not seen during training.
        """
        user_ids = list(
            map(
                lambda user: self.user2index.get(user, np.NaN),
                test[self.col_user].unique(),
            )
        )
        if any(np.isnan(user_ids)):
            raise ValueError("SAR cannot score users that are not in the training set")

        logger.info("Calculating recommendation scores")
        test_scores = self.user_affinity[user_ids, :].dot(self.item_similarity)

        if isinstance(test_scores, sparse.spmatrix):
            test_scores = test_scores.toarray()

        if self.normalize:
            counts = self.unity_user_affinity[user_ids, :].dot(self.item_similarity)
            user_min_scores = (
                np.tile(counts.min(axis=1)[:, np.newaxis], test_scores.shape[1])
                * self.rating_min
            )
            user_max_scores = (
                np.tile(counts.max(axis=1)[:, np.newaxis], test_scores.shape[1])
                * self.rating_max
            )
            test_scores = rescale(
                test_scores,
                self.rating_min,
                self.rating_max,
                user_min_scores,
                user_max_scores,
            )

        if remove_seen:
            logger.info("Removing seen items")
            test_scores += self.user_affinity[user_ids, :] * -np.inf

        return test_scores

    def recommend_k_items(
        self,
        test: pd.DataFrame,
        top_k: int = 10,
        sort_top_k: bool = True,
        remove_seen: bool = False,
    ) -> pd.DataFrame:
        """Generate top-K item recommendations for each test user.

        Args:
            test: DataFrame with user column identifying users to recommend for.
            top_k: Number of items to recommend per user.
            sort_top_k: Sort recommendations by score descending.
            remove_seen: Exclude items seen during training.

        Returns:
            DataFrame with columns [col_user, col_item, col_prediction].
        """
        test_scores = self.score(test, remove_seen=remove_seen)

        top_items, top_scores = get_top_k_scored_items(
            scores=test_scores, top_k=top_k, sort_top_k=sort_top_k
        )

        df = pd.DataFrame(
            {
                self.col_user: np.repeat(
                    test[self.col_user].drop_duplicates().values, top_items.shape[1]
                ),
                self.col_item: [self.index2item[item] for item in top_items.flatten()],
                self.col_prediction: top_scores.flatten(),
            }
        )
        return df.replace(-np.inf, np.nan).dropna()

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Predict scores for specific user-item pairs in the test set.

        Args:
            test: DataFrame with user and item columns.

        Returns:
            DataFrame with columns [col_user, col_item, col_prediction].
        """
        test_scores = self.score(test)
        user_ids = np.asarray(
            list(
                map(
                    lambda user: self.user2index.get(user, np.NaN),
                    test[self.col_user].values,
                )
            )
        )

        item_ids = np.asarray(
            list(
                map(
                    lambda item: self.item2index.get(item, np.NaN),
                    test[self.col_item].values,
                )
            )
        )
        nans = np.isnan(item_ids)
        if any(nans):
            logger.warning(
                "Items found in test not seen during training, "
                "new items will have score of 0"
            )
            test_scores = np.append(test_scores, np.zeros((self.n_users, 1)), axis=1)
            item_ids[nans] = self.n_items
            item_ids = item_ids.astype("int64")

        return pd.DataFrame(
            {
                self.col_user: test[self.col_user].values,
                self.col_item: test[self.col_item].values,
                self.col_prediction: test_scores[user_ids, item_ids],
            }
        )
