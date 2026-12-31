# Project 016 — AquaGuard: Water Quality Intelligence

A data-science application for exploring water-quality measurements, identifying unusual readings, and estimating whether a sample meets the demo project's safe/unsafe classification criteria.

## What it includes
- Reproducible synthetic water-quality dataset generator
- Input validation and preprocessing pipeline
- Random Forest and Logistic Regression model comparison
- Classification metrics and confusion matrix report
- Isolation Forest anomaly scoring
- CLI prediction for a single water sample
- Streamlit dashboard for exploration and predictions
- Automated unit tests

> **Important:** The bundled data is synthetic. The safe/unsafe label is generated from illustrative rules, not official drinking-water standards. This project is for learning and demonstration only. It is not a certified water-testing system and must not be used to make health or safety decisions.

## Project structure
```text
Project_016_AquaGuard_Water_Quality_Intelligence/
├── data/sample_water_quality.csv
├── models/                         # created after training
├── reports/                        # created after training
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── pipeline.py
│   ├── train.py
│   ├── predict.py
│   └── dashboard.py
├── tests/test_project.py
├── requirements.txt
└── README.md
```

## Setup — Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 1. Generate a new dataset (optional)
```powershell
python -m src.generate_data --output data/water_quality.csv --rows 2500
```

The repository already includes `data/sample_water_quality.csv`, so this step is optional.

## 2. Train and evaluate
```powershell
python -m src.train --data data/sample_water_quality.csv
```

Training creates:
- `models/aquaguard_classifier.joblib`
- `models/aquaguard_anomaly_detector.joblib`
- `reports/metrics.json`
- `reports/model_comparison.csv`
- `reports/confusion_matrix.csv`
- `reports/feature_importance.csv`

## 3. Run a sample prediction
```powershell
python -m src.predict --ph 7.2 --turbidity 1.1 --dissolved_oxygen 7.4 --conductivity 420 --temperature 24 --nitrate 3.2 --chlorine 0.4 --tds 280 --organic_carbon 2.1
```

## 4. Launch the dashboard
```powershell
streamlit run src/dashboard.py
```
Open the local URL printed by Streamlit.

## 5. Run tests
```powershell
python -m unittest discover -s tests -v
```

## Features
| Feature | Unit / meaning |
|---|---|
| `ph` | pH value |
| `turbidity` | NTU (illustrative) |
| `dissolved_oxygen` | mg/L |
| `conductivity` | µS/cm |
| `temperature` | °C |
| `nitrate` | mg/L |
| `chlorine` | mg/L |
| `tds` | mg/L |
| `organic_carbon` | mg/L |
| `label` | Synthetic target: `safe` / `unsafe` |

## Methodology
1. Validate required columns and target labels.
2. Split data into stratified train/test sets.
3. Impute missing numeric values and scale inputs for Logistic Regression.
4. Compare Logistic Regression and Random Forest using F1-score.
5. Save the best complete preprocessing/model pipeline.
6. Fit an Isolation Forest on the training feature matrix for anomaly exploration.

## Responsible-use and limitations
- Synthetic labels are generated using transparent illustrative thresholds and injected noise.
- Model scores on synthetic data are not evidence of real-world accuracy.
- Real water-quality assessment requires calibrated instruments, representative sampling, laboratory methods, and applicable local regulatory standards.
- An anomaly is not automatically contamination; it is a reading that differs from patterns in the training data.

## Future enhancements
- Validate against a properly sourced, licensed real-world water-quality dataset
- Add location-aware sampling maps
- Track measurements over time and detect sensor drift
- Add model cards, calibration and threshold analysis
