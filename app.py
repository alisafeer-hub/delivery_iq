"""
DeliveryIQ - File 4 of 4: app.py
================================
Run from project folder (after train.py):
  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pipeline import RAW_SAFE_FEATURES, add_domain_features
from predict import ARTIFACT_PATH, score_dataframe, score_order

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
METRICS_PATH = ROOT / "artifacts" / "metrics_summary.json"
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Loads the saved `deliveryiq_v1.joblib` pipeline and validates every order before scoring.")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved joblib pipeline once per Streamlit session."""
    return joblib.load(ARTIFACT_PATH)


@st.cache_data
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def compute_order_segments(k: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stretch: Cluster historical orders into K groups using checkout-safe features only."""
    df = pd.read_csv(DATA_PATH)
    X_seg = df[RAW_SAFE_FEATURES].copy()
    scaled = StandardScaler().fit_transform(X_seg)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["segment"] = km.fit_predict(scaled)
    summary = (
        df.groupby("segment")
        .agg(
            orders=("order_id", "count"),
            avg_distance_km=("distance_km", "mean"),
            avg_items=("item_count", "mean"),
            avg_est_prep=("estimated_prep_mins", "mean"),
            rainy_rate=("is_rainy", "mean"),
            peak_rate=("is_peak_hour", "mean"),
            late_rate=("is_late", "mean"),
        )
        .round(2)
        .reset_index()
    )
    return df, summary


model = load_model()
metrics = load_metrics()

threshold = st.sidebar.slider(
    "Warning probability cutoff",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05,
    help="Orders with predicted late probability >= cutoff trigger a late-delivery warning.",
)
st.sidebar.caption(
    "Lower cutoff catches more late orders (higher Recall) but triggers more false alarms (lower Precision)."
)

tab_single, tab_batch, tab_segments, tab_card = st.tabs([
    "Single-Order Prediction",
    "Batch CSV Upload",
    "Order Segments (K-Means)",
    "Model Card & Metrics",
])

with tab_single:
    st.subheader("Live Checkout-Time Risk Check")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5)
    with col2:
        item_count = st.number_input("Items", min_value=1, max_value=20, value=3, step=1)
    with col3:
        estimated_prep_mins = st.number_input("Est. prep (min)", min_value=2, max_value=60, value=11, step=1)
    with col4:
        is_rainy = st.selectbox("Rainy?", [0, 1], index=1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    with col5:
        is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

    raw_input = {
        "distance_km": distance_km,
        "item_count": item_count,
        "estimated_prep_mins": estimated_prep_mins,
        "is_rainy": is_rainy,
        "is_peak_hour": is_peak_hour,
    }
    derived = add_domain_features(pd.DataFrame([raw_input])).iloc[0]
    result = score_order(raw_input, threshold=threshold, model=model)

    label = "WARN: High Late Risk" if result["warn_late"] else "On Time (No Warning)"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Late Probability", f"{result['prob_late']:.1%}")
    m2.metric(f"Decision (cutoff = {threshold:.0%})", label)
    m3.metric("Est. Total Time (proxy)", f"{derived['estimated_total_mins']:.1f} min")
    m4.metric("Distance Band", str(derived["distance_band"]).title())

    if result["warn_late"]:
        st.warning(
            "High late-delivery risk at checkout. Consider proactively updating the ETA or prioritizing rider dispatch."
        )
    else:
        st.success("Order is expected to arrive on time under current checkout conditions.")

with tab_batch:
    st.subheader("Batch CSV Scoring")
    st.write(
        "Upload a CSV containing columns: `distance_km`, `item_count`, `estimated_prep_mins`, "
        "`is_rainy`, `is_peak_hour`. Invalid rows are rejected cleanly without crashing."
    )
    uploaded_file = st.file_uploader("Upload orders CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in RAW_SAFE_FEATURES if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required column(s): {', '.join(missing_cols)}")
        else:
            scored_df = score_dataframe(batch_df, threshold=threshold, model=model)
            total_rows = len(scored_df)
            rejected_rows = int((scored_df["status"] != "OK").sum())
            valid_rows = total_rows - rejected_rows
            flagged_rows = int(scored_df["warn_late"].sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Rows", total_rows)
            k2.metric("Valid Scored", valid_rows)
            k3.metric("Rejected Invalid", rejected_rows)
            k4.metric("Flagged Late", flagged_rows)

            st.dataframe(scored_df, use_container_width=True)
            csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Scored CSV",
                data=csv_bytes,
                file_name="deliveryiq_scored_orders.csv",
                mime="text/csv",
            )
    else:
        st.info("No file uploaded yet. Try uploading `data/new_orders.csv` to test batch scoring.")

with tab_segments:
    st.subheader("Order Segments (Stretch: K-Means Clustering)")
    st.caption(
        "Groups historical orders using only checkout-safe features (no leakage columns) "
        "so ops teams can inspect which order profiles carry the highest late rates."
    )
    if DATA_PATH.exists():
        k_clusters = st.slider("Number of segments (K)", min_value=2, max_value=6, value=3)
        _, seg_summary = compute_order_segments(k=k_clusters)
        st.dataframe(seg_summary, use_container_width=True)
        st.bar_chart(seg_summary.set_index("segment")["late_rate"])
    else:
        st.info("Dataset `data/delivery_orders.csv` not found.")

with tab_card:
    if metrics is not None:
        st.subheader("Validation Scoreboard & Winning Metrics")
        st.dataframe(pd.DataFrame(metrics["scoreboard"]), use_container_width=True)
        cm = metrics["val_confusion_matrix"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Negatives (TN)", cm["tn"])
        c2.metric("False Positives (FP)", cm["fp"])
        c3.metric("False Negatives (FN)", cm["fn"])
        c4.metric("True Positives (TP)", cm["tp"])
        st.divider()

    st.subheader("Model Card")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("MODEL_CARD.md not found.")
