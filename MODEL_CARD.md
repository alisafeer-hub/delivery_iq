# Model Card: DeliveryIQ Late-Risk Classifier v1

## Intended Use & Prediction Moment
- **Intended Use:** Warn QuickBite operations and customers at checkout when an order has a high risk of arriving **more than 30 minutes late** (`is_late = 1`).
- **Prediction Moment:** Immediately after checkout. Only checkout-time features are permitted.
- **Target (`y`):** `is_late` (`1` if `delivery_mins > 30`, else `0`).
- **Safe Features (`X`):** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, plus derived checkout-safe features: `estimated_total_mins`, `distance_band`, and `condition_type`.
- **Rejected Columns (Leakage / Non-Features):**
  - `actual_prep_mins` (future leakage — unknown until kitchen finishes cooking)
  - `delivery_mins` (future leakage — directly defines `is_late` after delivery)
  - `order_id` (arbitrary identifier with no predictive meaning)
  - In production, PII fields (customer name, phone number, CNIC, exact home address) are also strictly excluded.

## Dataset & Split
- **Source:** `data/delivery_orders.csv` (300 fictional QuickBite orders; 263 on-time, 37 late = **12.3%** positive class; zero missing values).
- **Split:** Stratified **60 / 20 / 20** split with `random_state=42` performed **before** fitting any imputer, encoder, or scaler:
  - Train: **180 rows** (23 late)
  - Validation: **60 rows** (7 late)
  - Sealed Test: **60 rows** (7 late — kept untouched until model and threshold choices were locked)
- **Preprocessing Pipeline:** `SimpleImputer` (median numeric, most_frequent categorical) + `StandardScaler` (numeric) + `OneHotEncoder(handle_unknown="ignore")` (categorical) inside a single `ColumnTransformer` + `Pipeline`.

## Baseline & Candidate Model Comparison (Validation Set, n=60)

| Model | Val P (0.50) | Val R (0.50) | Val F1 (0.50) | Val P (0.35) | Val R (0.35) | Val F1 (0.35) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DummyClassifier(most_frequent)` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **`LogisticRegression` (Winner)** | 0.600 | 0.429 | 0.500 | **0.667** | **0.857** | **0.750** |
| `DecisionTree(max_depth=3)` | 0.600 | 0.429 | 0.500 | 0.500 | 0.857 | 0.632 |
| `RandomForest(100)` | 0.500 | 0.714 | 0.588 | 0.545 | 0.857 | 0.667 |
| `LogReg(GridSearchCV, C=2.0)` | 0.600 | 0.429 | 0.500 | 0.667 | 0.857 | 0.750 |

- **Stretch Tuning:** 5-fold stratified `GridSearchCV` on the training set selected `C=2.0, class_weight=None` (mean CV F1 = **0.574**). It tied default `LogisticRegression` on validation at cutoff `0.35` (F1 = **0.750**), so we kept the simpler default `LogisticRegression` pipeline.

## Winning Model Evaluation & Confusion Matrix
- **Model:** `LogisticRegression` (inside full preprocessing `Pipeline`)
- **Chosen Cutoff:** **0.35** (probability >= 0.35 triggers late warning)
- **Validation Confusion Matrix (cutoff = 0.35):**
  - **TN = 50** (correctly predicted on-time)
  - **FP = 3** (false alarms — warned late, arrived on time)
  - **FN = 1** (missed late order — predicted on-time, arrived late)
  - **TP = 6** (correctly warned late)
  - **Precision = 0.667 | Recall = 0.857 | F1 = 0.750**
- **Sealed Test Set Check (cutoff = 0.35, evaluated once after locking choices):**
  - **TN = 50 | FP = 3 | FN = 2 | TP = 5**
  - **Precision = 0.625 | Recall = 0.714 | F1 = 0.667**

### Cutoff Choice Trade-Off (`LogisticRegression`, Validation)

| Cutoff | TN | FP | FN | TP | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 48 | 5 | 1 | 6 | 0.545 | 0.857 | 0.667 |
| 0.30 | 49 | 4 | 1 | 6 | 0.600 | 0.857 | 0.706 |
| **0.35** | **50** | **3** | **1** | **6** | **0.667** | **0.857** | **0.750** |
| 0.40 | 51 | 2 | 1 | 6 | 0.750 | 0.857 | 0.800 |
| 0.50 | 51 | 2 | 4 | 3 | 0.600 | 0.429 | 0.500 |

- At the default **0.50** cutoff, the model misses **4 out of 7** late orders (Recall = 0.429) — causing frustrated customers, cold food, and support complaints.
- Lowering the cutoff to **0.35** catches **6 out of 7** late orders (Recall = 0.857) while generating only **3 false alarms**. In practice, the cost of a mild proactive warning or small voucher (FP) is lower than an unwarned late delivery with cold food (FN).

## Error Analysis (Validation Set, Cutoff = 0.35)
1. **False Positive (FP) — Order #259:**
   - Inputs: `distance_km=6.7`, `item_count=3`, `estimated_prep_mins=12`, `is_rainy=0`, `is_peak_hour=1`.
   - Model predicted **`prob_late = 0.564`** (flagged late), but it arrived in **24 mins (`is_late=0`)**.
   - **Why:** Long peak-hour orders usually carry high delay risk, but post-delivery data shows the kitchen beat its estimate (`actual_prep_mins=9` vs `12` estimated) and rider travel was fast.
2. **False Positive (FP) — Order #54 (borderline):**
   - Inputs: `distance_km=2.6`, `item_count=6`, `estimated_prep_mins=12`, `is_rainy=1`, `is_peak_hour=1`.
   - Model predicted **`prob_late = 0.375`** (barely above `0.35`), and it arrived in **30 mins (`is_late=0`)** — literally 1 minute under the 31-minute late threshold.
3. **False Negative (FN) — Order #240:**
   - Inputs: `distance_km=3.4`, `item_count=5`, `estimated_prep_mins=13`, `is_rainy=0`, `is_peak_hour=0`.
   - Model predicted **`prob_late = 0.008`** (missed), yet it arrived in **31 mins (`is_late=1`)**.
   - **Why:** At checkout, it looked low-risk (short-medium distance, clear weather, off-peak). Post-delivery data shows a slower-than-expected kitchen (`actual_prep_mins=15` vs `13`) plus travel delay pushed it 1 minute over the cutoff.

## Subgroup Fairness & Limitations

Validation subgroup breakdown (`LogisticRegression`, cutoff = 0.35):

| Subgroup | Orders (n) | Actual Late | Flagged | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `is_rainy=0` | 48 | 6 | 7 | 0.71 | 0.83 | 0.77 |
| `is_rainy=1` | 12 | 1 | 2 | 0.50 | 1.00 | 0.67 |
| `is_peak_hour=0` | 38 | 2 | 1 | 1.00 | 0.50 | 0.67 |
| `is_peak_hour=1` | 22 | 5 | 8 | 0.62 | 1.00 | 0.77 |

- **Small sample size:** Only **7 late orders** appear in validation (`n=60`) and **1** in the rainy validation subgroup, so metrics can shift sharply from one order.
- **Peak vs off-peak gap:** Off-peak recall is lower (0.50) than peak recall (1.00), meaning sudden kitchen slowdowns outside rush hours are more likely to be missed.
- **Missing fairness attributes:** No neighborhood/area or rider-shift data is included, so production rollout must audit neighborhood-level error rates to avoid systematically flagging or over-promising in specific areas.
- **Data drift risk:** Traffic patterns and rider availability change drastically during **monsoon rains, public holidays, or fuel shortages**. Track rolling Precision/Recall and feature distributions weekly and retrain when drift appears.

## When NOT to Use ML
Do **not** use machine learning for **deterministic delivery fee calculation** (for example, `fee = distance_km * PKR 50` or a fixed surge table). Deterministic rules are exact, auditable, fast, and never produce unpredictable pricing errors.
