"""Streamlit dashboard for the AquaGuard demonstration project."""
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib
from src.pipeline import FEATURES
             
st.set_page_config(page_title="AquaGuard | Water Quality Intelligence", page_icon="💧", layout="wide")
st.title("💧 AquaGuard — Water Quality Intelligence")
st.caption("Synthetic-data demonstration only. Not a certified water-testing tool.")

data_path = Path("data/sample_water_quality.csv")
if not data_path.exists():
    st.error("Sample dataset not found. Run the dashboard from the project root.")
    st.stop()
data = pd.read_csv(data_path)

c1, c2, c3 = st.columns(3)
c1.metric("Samples in demo dataset", f"{len(data):,}")
c2.metric("Safe-labelled samples", f"{(data.label == 'safe').sum():,}")
c3.metric("Unsafe-labelled samples", f"{(data.label == 'unsafe').sum():,}")

st.subheader("Explore measurements")
chosen = st.multiselect("Select measurements", FEATURES, default=["ph", "turbidity", "dissolved_oxygen"])
if chosen:
    st.dataframe(data[chosen + ["label"]].head(100), use_container_width=True)
st.subheader("Label distribution")
st.bar_chart(data["label"].value_counts())

st.subheader("Classify a sample")
model_path = Path("models/aquaguard_classifier.joblib")
if not model_path.exists():
    st.info("Train the model first: `python -m src.train --data data/sample_water_quality.csv`")
else:
    model = joblib.load(model_path)
    defaults = data[FEATURES].median(numeric_only=True).to_dict()
    with st.form("sample_form"):
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(FEATURES):
            with cols[i % 3]:
                values[feature] = st.number_input(feature.replace("_", " ").title(),
                    value=float(defaults[feature]), format="%.3f")
        submitted = st.form_submit_button("Analyze sample")
    if submitted:
        sample = pd.DataFrame([values])
        pred = str(model.predict(sample)[0])
        unsafe_idx = list(model.classes_).index("unsafe")
        prob = float(model.predict_proba(sample)[0, unsafe_idx])
        st.metric("Model classification", pred.upper())
        st.metric("Model-estimated unsafe probability", f"{prob:.1%}")
        st.warning("This is a synthetic ML demonstration, not a water-safety assessment.")
