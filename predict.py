"""
DeliveryIQ - File 3 of 4: predict.py
====================================
Run from project folder (after train.py):
  python predict.py

Loads `artifacts/deliveryiq_v1.joblib` in a fresh process, validates each order with
Pydantic BEFORE calling `.predict_proba()`, logs rejected rows cleanly for ops monitoring,
and scores `data/new_orders.csv`.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("deliveryiq.predict")


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""

    distance_km: float = Field(..., gt=0, le=50, description="Delivery distance in km (0, 50]")
    item_count: int = Field(..., ge=1, le=50, description="Number of items in the order [1, 50]")
    estimated_prep_mins: float = Field(..., ge=1, le=120, description="Estimated kitchen prep mins [1, 120]")
    is_rainy: int = Field(..., ge=0, le=1, description="Binary weather flag: 0=clear, 1=rainy")
    is_peak_hour: int = Field(..., ge=0, le=1, description="Binary rush flag: 0=off-peak, 1=peak")


def score_order(raw_order: dict, threshold: float = 0.35, model=None) -> dict:
    """Validate one checkout order with Pydantic and return late probability + warning flag."""
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1])
    return {
        "prob_late": round(prob_late, 3),
        "warn_late": bool(prob_late >= threshold),
    }


def score_dataframe(df: pd.DataFrame, threshold: float = 0.35, model=None) -> pd.DataFrame:
    """Batch-score a DataFrame, rejecting invalid rows cleanly and logging them."""
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    results = []
    rejected_count = 0

    for idx, row in df.iterrows():
        raw_row = row.to_dict()
        try:
            scored = score_order(raw_row, threshold=threshold, model=pipe)
            results.append({**raw_row, **scored, "status": "OK"})
        except ValidationError as err:
            rejected_count += 1
            first_err = err.errors()[0]
            field = ".".join(str(loc) for loc in first_err.get("loc", []))
            msg = first_err.get("msg", "Invalid input")
            logger.warning("Rejected row %s (%s): %s | input=%s", idx, field, msg, raw_row)
            results.append({
                **raw_row,
                "prob_late": None,
                "warn_late": False,
                "status": f"REJECTED ({field}): {msg}",
            })

    logger.info(
        "Batch scored %d rows (%d valid, %d rejected) at threshold=%.2f",
        len(df),
        len(df) - rejected_count,
        rejected_count,
        threshold,
    )
    return pd.DataFrame(results)


def score_csv(csv_path: Path, threshold: float = 0.35) -> pd.DataFrame:
    """Batch-score a CSV file from disk, rejecting invalid rows cleanly instead of crashing."""
    df = pd.read_csv(csv_path)
    return score_dataframe(df, threshold=threshold)


if __name__ == "__main__":
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first to create artifacts/deliveryiq_v1.joblib.")
    scored_df = score_csv(NEW_ORDERS_PATH, threshold=0.35)
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(scored_df.to_string(index=False))
