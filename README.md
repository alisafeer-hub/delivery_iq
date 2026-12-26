# DeliveryIQ: QuickBite Late-Delivery Warning App

End-to-end scikit-learn classification project that flags QuickBite orders at checkout when they are at high risk of arriving **more than 30 minutes late**.

## Problem Framing & Leakage Check

- **Target (`y`):** `is_late` (binary: `1` if `delivery_mins > 30`, `0` otherwise).
- **Safe checkout-time features (`X`):**
  - Raw: `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`
  - Engineered in `pipeline.py`: `estimated_total_mins` (`estimated_prep_mins + 2 * distance_km`), `distance_band` (`short` / `medium` / `long`), `condition_type` (`clear_offpeak` / `clear_peak` / `rain_offpeak` / `rain_peak`)
- **Rejected columns (never passed to the model):**
  - `actual_prep_mins` — future leakage (only known after the kitchen finishes preparing the order).
  - `delivery_mins` — future leakage (post-delivery outcome that directly determines `is_late`).
  - `order_id` — arbitrary row identifier with no causal signal.
  - Note: Any PII columns (`name`, `phone`, `CNIC`, exact street address) would also be rejected in production.

## Project Structure

| File | Purpose |
| --- | --- |
| `pipeline.py` | Checkout-safe feature engineering + `SimpleImputer`, `StandardScaler`, `OneHotEncoder` inside `ColumnTransformer` + `Pipeline` |
| `train.py` | Stratified 60/20/20 split (`random_state=42`), compares Dummy baseline vs candidate models + `GridSearchCV`, logs confusion matrix / error analysis / subgroup checks, saves `artifacts/deliveryiq_v1.joblib` and `artifacts/metrics_summary.json` |
| `predict.py` | Pydantic schema validation before inference, ops logging for rejected rows, fresh-process `joblib.load()` batch scoring |
| `app.py` | Streamlit UI with Single-Order Prediction, Batch CSV Upload & Download, K-Means Order Segments (stretch), and Model Card |
| `MODEL_CARD.md` | Intended use, validation metrics, cutoff trade-off, error analysis, subgroup fairness, drift risks, and when NOT to use ML |
| `tests/test_deliveryiq.py` | Unit tests covering training, artifact reload, invalid-input rejection, and mixed batch scoring |

## Setup & Run Commands

Run all commands from the `DeliveryIQ_Assignment_3` folder:

```bash
# 1. Install dependencies (if not already installed)
pip install pandas scikit-learn joblib pydantic streamlit pytest

# 2. Train, compare models, run error analysis & save pipeline artifact
python train.py

# 3. Run batch inference on data/new_orders.csv (loads saved .joblib in a fresh process)
python predict.py

# 4. Run automated unit tests
python -m pytest -q tests

# 5. Launch the Streamlit app
streamlit run app.py
```
