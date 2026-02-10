"""Basic tests for the SAR model."""

import numpy as np
import pandas as pd
import pytest

from src.models.sar import SARSingleNode
from src.data.splitters import python_stratified_split
from src.evaluation.metrics import precision_at_k, recall_at_k


@pytest.fixture
def sample_data():
    """Create a small synthetic dataset for testing."""
    np.random.seed(42)
    n_users = 20
    n_items = 30
    n_interactions = 200

    users = np.random.randint(1, n_users + 1, size=n_interactions)
    items = np.random.randint(1, n_items + 1, size=n_interactions)
    ratings = np.random.uniform(1, 5, size=n_interactions).astype("float32")
    timestamps = np.random.randint(0, 1_000_000, size=n_interactions)

    df = pd.DataFrame({
        "userID": users,
        "itemID": items,
        "rating": ratings,
        "timestamp": timestamps,
    })
    # Remove duplicates
    df = df.drop_duplicates(subset=["userID", "itemID"])
    return df


def test_sar_fit_and_recommend(sample_data):
    """Test that SAR can fit and produce recommendations."""
    train, test = python_stratified_split(sample_data, ratio=0.75, seed=42)

    model = SARSingleNode(similarity_type="jaccard")
    model.fit(train)

    assert model.user_affinity is not None
    assert model.item_similarity is not None

    recs = model.recommend_k_items(test, top_k=5, remove_seen=True)
    assert len(recs) > 0
    assert "userID" in recs.columns
    assert "itemID" in recs.columns
    assert "prediction" in recs.columns


def test_sar_predict(sample_data):
    """Test that SAR can predict scores for specific user-item pairs."""
    train, test = python_stratified_split(sample_data, ratio=0.75, seed=42)

    model = SARSingleNode(similarity_type="jaccard")
    model.fit(train)

    preds = model.predict(test)
    assert len(preds) == len(test)
    assert "prediction" in preds.columns


def test_sar_invalid_similarity():
    """Test that invalid similarity type raises ValueError."""
    with pytest.raises(ValueError):
        SARSingleNode(similarity_type="invalid")


def test_evaluation_metrics(sample_data):
    """Test that evaluation metrics return valid values."""
    train, test = python_stratified_split(sample_data, ratio=0.75, seed=42)

    model = SARSingleNode(similarity_type="jaccard")
    model.fit(train)
    recs = model.recommend_k_items(test, top_k=5, remove_seen=True)

    p_at_k = precision_at_k(test, recs, k=5)
    r_at_k = recall_at_k(test, recs, k=5)

    assert 0.0 <= p_at_k <= 1.0
    assert 0.0 <= r_at_k <= 1.0
