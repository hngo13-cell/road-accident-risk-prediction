from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "drift_test_sample.csv"


FEATURES = [
    "road_type",
    "num_lanes",
    "curvature",
    "speed_limit",
    "lighting",
    "weather",
    "road_signs_present",
    "public_road",
    "time_of_day",
    "holiday",
    "school_season",
    "num_reported_accidents",
]


def main():
    df = pd.read_csv(TRAIN_PATH)

    sample = df[FEATURES].head(100).copy()

    # Intentionally shift several input distributions
    # to demonstrate monitoring behavior.
    sample["speed_limit"] = 100
    sample["road_type"] = "highway"
    sample["weather"] = "rainy"

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUTPUT_PATH, index=False)

    print("Drift demonstration sample created.")
    print(f"Rows: {len(sample)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()