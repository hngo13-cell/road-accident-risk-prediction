from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
REFERENCE_PATH = PROJECT_ROOT / "monitoring" / "reference_profile.json"


NUMERIC_FEATURES = [
    "num_lanes",
    "curvature",
    "speed_limit",
    "num_reported_accidents",
]

CATEGORICAL_FEATURES = [
    "road_type",
    "lighting",
    "weather",
    "time_of_day",
    "road_signs_present",
    "public_road",
    "holiday",
    "school_season",
]

BOOLEAN_FEATURES = [
    "road_signs_present",
    "public_road",
    "holiday",
    "school_season",
]


def normalize_categorical(series: pd.Series, feature: str) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()

    if feature in BOOLEAN_FEATURES:
        normalized = normalized.replace(
            {
                "1": "true",
                "1.0": "true",
                "true": "true",
                "yes": "true",
                "0": "false",
                "0.0": "false",
                "false": "false",
                "no": "false",
            }
        )

    return normalized


def normalized_distribution(series: pd.Series, feature: str) -> dict:
    normalized = normalize_categorical(series, feature)

    values = normalized.value_counts(
        normalize=True,
        dropna=False,
    )

    return {
        str(key): float(value)
        for key, value in values.items()
    }


def main():
    df = pd.read_csv(TRAIN_PATH)

    reference = {
        "source": "data/train.csv",
        "n_rows": int(len(df)),
        "numeric_features": {},
        "categorical_features": {},
    }

    for feature in NUMERIC_FEATURES:
        reference["numeric_features"][feature] = {
            "mean": float(df[feature].mean()),
            "std": float(df[feature].std(ddof=0)),
        }

    for feature in CATEGORICAL_FEATURES:
        reference["categorical_features"][feature] = {
            "distribution": normalized_distribution(
                df[feature],
                feature,
            )
        }

    REFERENCE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REFERENCE_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            reference,
            file,
            indent=2,
        )

    print("Training reference profile created successfully.")
    print(f"Rows profiled: {len(df):,}")
    print(f"Saved to: {REFERENCE_PATH}")


if __name__ == "__main__":
    main()