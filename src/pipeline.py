"""Shared schema and model-pipeline helpers."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
              
FEATURES = [
    "ph", "turbidity", "dissolved_oxygen", "conductivity", "temperature",
    "nitrate", "chlorine", "tds", "organic_carbon"
]
TARGET = "label"

def load_dataset(path):
    import pandas as pd
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = frame[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    frame[TARGET] = frame[TARGET].astype(str).str.lower()
    if not set(frame[TARGET].unique()).issubset({"safe", "unsafe"}):
        raise ValueError("label values must be 'safe' or 'unsafe'")
    if frame[TARGET].nunique() != 2:
        raise ValueError("Dataset must contain both safe and unsafe classes")
    return frame

def build_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), FEATURES)
    ])
