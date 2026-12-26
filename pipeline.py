"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Builds the leak-free preprocessing + classifier Pipeline.

Problem framing:
- Target (y): is_late (1 if delivery_mins > 30, else 0)
- Safe checkout-time features (X): distance_km, item_count, estimated_prep_mins,
  is_rainy, is_peak_hour + derived features (estimated_total_mins, distance_band, condition_type)
- Rejected columns (never passed to the model):
    * actual_prep_mins -> future leakage (only known after kitchen finishes preparing)
    * delivery_mins    -> future leakage (post-delivery outcome that defines is_late)
    * order_id         -> arbitrary ID with no causal predictive value
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]

NUMERIC_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
    "estimated_total_mins",
]

CATEGORICAL_FEATURES = [
    "distance_band",
    "condition_type",
]

SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REJECTED_COLUMNS = ["order_id", "actual_prep_mins", "delivery_mins"]
TARGET_COL = "is_late"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived numeric and categorical features."""
    out = df.copy()
    # Simple ETA proxy assuming ~2 mins travel per km on top of estimated kitchen prep.
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2.0 * out["distance_km"]

    # Checkout-safe categorical buckets for OneHotEncoder inside ColumnTransformer.
    out["distance_band"] = np.select(
        [out["distance_km"] <= 3.0, out["distance_km"] <= 6.0],
        ["short", "medium"],
        default="long",
    )
    out["condition_type"] = np.select(
        [
            (out["is_rainy"] == 1) & (out["is_peak_hour"] == 1),
            (out["is_rainy"] == 1) & (out["is_peak_hour"] == 0),
            (out["is_rainy"] == 0) & (out["is_peak_hour"] == 1),
        ],
        ["rain_peak", "rain_offpeak", "clear_peak"],
        default="clear_offpeak",
    )
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap numeric imputation + scaling, categorical imputation + one-hot encoding,
    and a classifier inside one leak-free scikit-learn Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000, random_state=42)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
