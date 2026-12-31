"""Predict a single water-quality sample using the trained demo model."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.pipeline import FEATURES
            
def predict(record, model_path="models/aquaguard_classifier.joblib"):
    model = joblib.load(model_path)
    frame = pd.DataFrame([{key: record[key] for key in FEATURES}])
    prediction = str(model.predict(frame)[0])
    classes = list(model.classes_)
    probability = float(model.predict_proba(frame)[0, classes.index("unsafe")])
    return {"prediction": prediction, "unsafe_probability": round(probability, 4)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/aquaguard_classifier.joblib")
    for feature in FEATURES:
        parser.add_argument(f"--{feature}", type=float, required=True)
    args = parser.parse_args()
    record = {feature: getattr(args, feature) for feature in FEATURES}
    print(predict(record, args.model))

if __name__ == "__main__":
    main()
