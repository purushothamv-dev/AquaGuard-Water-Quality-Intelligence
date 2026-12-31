"""Train classification and anomaly-detection models."""
from __future__ import annotations
import argparse
import json               
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.pipeline import FEATURES, TARGET, load_dataset, build_preprocessor

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    classes = list(model.classes_)
    p_unsafe = model.predict_proba(X_test)[:, classes.index("unsafe")]
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision_unsafe": round(float(precision_score(y_test, pred, pos_label="unsafe", zero_division=0)), 4),
        "recall_unsafe": round(float(recall_score(y_test, pred, pos_label="unsafe", zero_division=0)), 4),
        "f1_unsafe": round(float(f1_score(y_test, pred, pos_label="unsafe", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score((y_test == "unsafe").astype(int), p_unsafe)), 4)
    }

def train(data_path, output_dir="."):
    frame = load_dataset(data_path)
    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }
    fitted, metrics = {}, {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        metrics[name] = evaluate(pipe, X_test, y_test)

    best = max(metrics, key=lambda key: metrics[key]["f1_unsafe"])
    output = Path(output_dir)
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(parents=True, exist_ok=True)
    classifier_path = output / "models" / "aquaguard_classifier.joblib"
    anomaly_path = output / "models" / "aquaguard_anomaly_detector.joblib"
    joblib.dump(fitted[best], classifier_path)

    # Fit anomaly detector on preprocessed training observations.
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)
    anomaly = IsolationForest(contamination=0.05, random_state=42)
    anomaly.fit(transformed)
    joblib.dump({"preprocessor": preprocessor, "detector": anomaly}, anomaly_path)

    result = {
        "selected_model": best,
        "selection_metric": "f1_unsafe",
        "rows": int(len(frame)),
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        "metrics": metrics,
        "warning": "Synthetic demonstration data; results do not represent real water safety performance."
    }
    (output / "reports" / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(metrics).T.rename_axis("model").to_csv(output / "reports" / "model_comparison.csv")
    labels = ["safe", "unsafe"]
    cm = confusion_matrix(y_test, fitted[best].predict(X_test), labels=labels)
    pd.DataFrame(cm, index=[f"actual_{x}" for x in labels],
                 columns=[f"predicted_{x}" for x in labels]).to_csv(output / "reports" / "confusion_matrix.csv")
    importances = getattr(fitted[best].named_steps["model"], "feature_importances_", None)
    if importances is not None:
        pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values(
            "importance", ascending=False
        ).to_csv(output / "reports" / "feature_importance.csv", index=False)
    print(json.dumps(result, indent=2))
    print(f"Saved classifier: {classifier_path}")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sample_water_quality.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    train(args.data, args.output_dir)

if __name__ == "__main__":
    main()
