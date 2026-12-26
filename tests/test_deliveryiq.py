"""Unit tests for the DeliveryIQ pipeline, validation, and batch scoring."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import predict
import train


def test_train_and_fresh_predict():
    """Verify train.py saves deliveryiq_v1.joblib + metrics_summary.json and predict.py scores valid rows."""
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert train.METRICS_PATH.exists()
    assert len(scoreboard) >= 3
    assert "DummyClassifier" in scoreboard["Model"].values

    res = predict.score_order(
        {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1},
        threshold=0.35,
    )
    assert 0.0 <= res["prob_late"] <= 1.0
    assert isinstance(res["warn_late"], bool)


def test_invalid_order_rejected():
    """Verify Pydantic rejects negative distance and out-of-range values before reaching the model."""
    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": -5.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0}
        )

    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": 4.0, "item_count": 0, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0}
        )

    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": 4.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 2, "is_peak_hour": 0}
        )


def test_batch_scoring_handles_mixed_rows():
    """Verify batch scoring rejects bad rows cleanly without crashing valid rows."""
    mixed = pd.DataFrame([
        {"distance_km": 2.5, "item_count": 1, "estimated_prep_mins": 8, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": -3.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 1, "is_peak_hour": 1},
        {"distance_km": 7.5, "item_count": 4, "estimated_prep_mins": 12, "is_rainy": 1, "is_peak_hour": 1},
    ])
    out = predict.score_dataframe(mixed, threshold=0.35)
    assert len(out) == 3
    assert out.loc[0, "status"] == "OK"
    assert out.loc[1, "status"].startswith("REJECTED")
    assert out.loc[2, "status"] == "OK"
    assert pd.isna(out.loc[1, "prob_late"])
