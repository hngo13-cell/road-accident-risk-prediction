from pathlib import Path
import argparse
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = PROJECT_ROOT / "monitoring" / "reference_profile.json"
REPORT_DIR = PROJECT_ROOT / "reports" / "monitoring"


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

REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Illustrative monitoring thresholds for this proof-of-concept.
NUMERIC_WARNING_THRESHOLD = 0.25
NUMERIC_DRIFT_THRESHOLD = 0.50

CATEGORICAL_WARNING_THRESHOLD = 0.10
CATEGORICAL_DRIFT_THRESHOLD = 0.20


def classify_score(
    score,
    warning_threshold,
    drift_threshold,
):
    if score >= drift_threshold:
        return "DRIFT"

    if score >= warning_threshold:
        return "WARNING"

    return "OK"


def normalize_categorical(
    series: pd.Series,
    feature: str,
) -> pd.Series:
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


def normalized_distribution(
    series: pd.Series,
    feature: str,
) -> dict:
    normalized = normalize_categorical(
        series,
        feature,
    )

    values = normalized.value_counts(
        normalize=True,
        dropna=False,
    )

    return {
        str(key): float(value)
        for key, value in values.items()
    }


def total_variation_distance(
    reference_dist,
    incoming_dist,
):
    categories = set(reference_dist) | set(incoming_dist)

    difference = sum(
        abs(
            reference_dist.get(category, 0.0)
            - incoming_dist.get(category, 0.0)
        )
        for category in categories
    )

    return 0.5 * difference


def check_numeric_feature(
    series,
    reference_stats,
):
    incoming_mean = float(series.mean())
    reference_mean = float(reference_stats["mean"])
    reference_std = float(reference_stats["std"])

    if reference_std == 0:
        score = (
            0.0
            if incoming_mean == reference_mean
            else float("inf")
        )
    else:
        score = (
            abs(incoming_mean - reference_mean)
            / reference_std
        )

    status = classify_score(
        score,
        NUMERIC_WARNING_THRESHOLD,
        NUMERIC_DRIFT_THRESHOLD,
    )

    return {
        "reference_mean": reference_mean,
        "incoming_mean": incoming_mean,
        "drift_score": float(score),
        "status": status,
    }


def check_categorical_feature(
    series,
    reference_info,
    feature,
):
    reference_dist = reference_info["distribution"]

    incoming_dist = normalized_distribution(
        series,
        feature,
    )

    score = total_variation_distance(
        reference_dist,
        incoming_dist,
    )

    status = classify_score(
        score,
        CATEGORICAL_WARNING_THRESHOLD,
        CATEGORICAL_DRIFT_THRESHOLD,
    )

    return {
        "drift_score": float(score),
        "status": status,
        "incoming_distribution": incoming_dist,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Monitor incoming road-condition data "
            "for input drift."
        )
    )

    parser.add_argument(
        "input_csv",
        help=(
            "CSV file containing road-condition "
            "observations."
        ),
    )

    args = parser.parse_args()

    input_path = Path(args.input_csv)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            "Reference profile not found. "
            "Run 'python monitoring/build_reference.py' first."
        )

    incoming_df = pd.read_csv(input_path)

    missing_features = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in incoming_df.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing required features: "
            + ", ".join(missing_features)
        )

    with open(
        REFERENCE_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        reference = json.load(file)

    feature_results = {}

    for feature in NUMERIC_FEATURES:
        feature_results[feature] = check_numeric_feature(
            incoming_df[feature],
            reference["numeric_features"][feature],
        )

    for feature in CATEGORICAL_FEATURES:
        feature_results[feature] = check_categorical_feature(
            incoming_df[feature],
            reference["categorical_features"][feature],
            feature,
        )

    drifted_features = [
        feature
        for feature, result in feature_results.items()
        if result["status"] == "DRIFT"
    ]

    warning_features = [
        feature
        for feature, result in feature_results.items()
        if result["status"] == "WARNING"
    ]

    if drifted_features:
        overall_status = "INVESTIGATE"
    elif warning_features:
        overall_status = "MONITOR"
    else:
        overall_status = "OK"

    report = {
        "reference_source": reference["source"],
        "incoming_file": str(
            input_path.relative_to(PROJECT_ROOT)
        ),
        "incoming_rows": int(len(incoming_df)),
        "overall_status": overall_status,
        "drifted_features": drifted_features,
        "warning_features": warning_features,
        "features": feature_results,
        "thresholds": {
            "numeric_warning": (
                NUMERIC_WARNING_THRESHOLD
            ),
            "numeric_drift": (
                NUMERIC_DRIFT_THRESHOLD
            ),
            "categorical_warning": (
                CATEGORICAL_WARNING_THRESHOLD
            ),
            "categorical_drift": (
                CATEGORICAL_DRIFT_THRESHOLD
            ),
        },
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        REPORT_DIR
        / f"{input_path.stem}_drift_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print()
    print(
        "Road Accident Risk - Input Drift Monitor"
    )
    print("=" * 42)
    print(
        f"Reference: {reference['source']}"
    )
    print(
        f"Incoming file: "
        f"{report['incoming_file']}"
    )
    print(
        f"Observations: {len(incoming_df):,}"
    )
    print()

    for feature, result in feature_results.items():
        print(
            f"{feature:<26} "
            f"{result['status']:<8} "
            f"score={result['drift_score']:.3f}"
        )

    print()
    print(
        f"Overall status: {overall_status}"
    )

    if drifted_features:
        print(
            "Investigate before relying on model predictions. "
            "Drift detected in: "
            + ", ".join(drifted_features)
        )

    elif warning_features:
        print(
            "Monitor incoming data. "
            "Warning-level change detected in: "
            + ", ".join(warning_features)
        )

    else:
        print(
            "No monitored feature exceeded "
            "the project drift thresholds."
        )

    print()
    print(
        f"Report saved to: {output_path}"
    )


if __name__ == "__main__":
    main()