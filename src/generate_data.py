"""Generate reproducible synthetic water-quality measurements."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
                  
FEATURES = [
    "ph", "turbidity", "dissolved_oxygen", "conductivity", "temperature",
    "nitrate", "chlorine", "tds", "organic_carbon"
]

def make_dataset(rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    if rows < 100:
        raise ValueError("rows must be at least 100")
    rng = np.random.default_rng(seed)
    ph = rng.normal(7.1, 0.75, rows).clip(4.5, 9.8)
    turbidity = rng.gamma(1.8, 1.15, rows).clip(0.05, 18)
    dissolved_oxygen = rng.normal(7.2, 1.25, rows).clip(1.0, 13)
    conductivity = rng.lognormal(5.8, 0.42, rows).clip(40, 2200)
    temperature = rng.normal(24, 5.0, rows).clip(4, 42)
    nitrate = rng.gamma(1.7, 2.1, rows).clip(0, 45)
    chlorine = rng.normal(0.45, 0.22, rows).clip(0, 2.5)
    tds = (conductivity * rng.normal(0.62, 0.07, rows)).clip(20, 1800)
    organic_carbon = rng.gamma(1.8, 1.25, rows).clip(0, 18)

    # Demonstration-only labels based on illustrative thresholds plus noise.
    risk = (
        (ph < 6.2) | (ph > 8.6) | (turbidity > 5.0)
        | (dissolved_oxygen < 4.0) | (conductivity > 1100)
        | (nitrate > 12.0) | (chlorine > 1.4) | (tds > 850)
        | (organic_carbon > 8.0)
    )
    label = np.where(risk, "unsafe", "safe")
    flip = rng.random(rows) < 0.035
    label = np.where(flip, np.where(label == "safe", "unsafe", "safe"), label)

    return pd.DataFrame({
        "ph": ph.round(3),
        "turbidity": turbidity.round(3),
        "dissolved_oxygen": dissolved_oxygen.round(3),
        "conductivity": conductivity.round(2),
        "temperature": temperature.round(2),
        "nitrate": nitrate.round(3),
        "chlorine": chlorine.round(3),
        "tds": tds.round(2),
        "organic_carbon": organic_carbon.round(3),
        "label": label
    })

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/water_quality.csv")
    parser.add_argument("--rows", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = make_dataset(args.rows, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Generated {len(frame):,} synthetic measurements: {output}")
    print(frame["label"].value_counts().to_string())

if __name__ == "__main__":
    main()
