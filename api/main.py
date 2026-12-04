from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

REGRESSION_MODEL_PATH = ARTIFACT_DIR / "regression_pipeline.joblib"
CLASSIFICATION_MODEL_PATH = ARTIFACT_DIR / "classification_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "classification_metadata.joblib"


# ---------------------------------------------------------
# Load saved artifacts
# ---------------------------------------------------------

try:
    regression_pipeline = joblib.load(REGRESSION_MODEL_PATH)
    classification_pipeline = joblib.load(CLASSIFICATION_MODEL_PATH)
    classification_metadata = joblib.load(METADATA_PATH)

except Exception as exc:
    raise RuntimeError(
        f"Could not load model artifacts: {exc}"
    ) from exc


# ---------------------------------------------------------
# Read saved classification threshold
# ---------------------------------------------------------

def get_metadata_value(metadata, keys, default):
    for key in keys:
        if key in metadata:
            return metadata[key]
    return default


CLASSIFICATION_THRESHOLD = float(
    get_metadata_value(
        classification_metadata,
        [
            "classification_threshold",
            "probability_threshold",
            "selected_threshold",
            "threshold",
        ],
        0.40,
    )
)

HIGH_RISK_TARGET_CUTOFF = float(
    get_metadata_value(
        classification_metadata,
        [
            "high_risk_target_cutoff",
            "high_risk_cutoff",
            "target_cutoff",
            "high_risk_threshold",
        ],
        0.46,
    )
)


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Road Accident Risk Prediction API",
    description=(
        "API for estimating accident risk and screening "
        "road-condition observations for higher-risk review."
    ),
    version="1.0.0",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
    },
)


# ---------------------------------------------------------
# Input schema
# ---------------------------------------------------------

class RoadConditionInput(BaseModel):
    road_type: str

    num_lanes: int = Field(..., ge=1)

    curvature: float = Field(..., ge=0)

    speed_limit: float = Field(..., gt=0)

    lighting: str
    weather: str

    road_signs_present: bool
    public_road: bool

    time_of_day: str

    holiday: bool
    school_season: bool

    num_reported_accidents: int = Field(..., ge=0)

    class Config:
        extra = "forbid"


# ---------------------------------------------------------
# Output schema
# ---------------------------------------------------------

class PredictionOutput(BaseModel):
    estimated_accident_risk: float
    high_risk_probability: float
    high_risk_flag: bool
    review_priority: str
    classification_threshold: float


# ---------------------------------------------------------
# Helper
# ---------------------------------------------------------

def get_review_priority(probability: float) -> str:

    if probability >= 0.75:
        return "HIGH"

    if probability >= CLASSIFICATION_THRESHOLD:
        return "MEDIUM"

    return "LOW"


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Road Accident Risk Prediction API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "regression_model_loaded": regression_pipeline is not None,
        "classification_model_loaded": classification_pipeline is not None,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "high_risk_target_cutoff": HIGH_RISK_TARGET_CUTOFF,
    }


# ---------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: RoadConditionInput):

    try:

        # Convert Pydantic input to dictionary
        if hasattr(input_data, "model_dump"):
            row = input_data.model_dump()
        else:
            row = input_data.dict()

        # Convert one observation into DataFrame
        input_df = pd.DataFrame([row])

        # Regression prediction
        estimated_risk = float(
            regression_pipeline.predict(input_df)[0]
        )

        # Logistic Regression probability
        high_risk_probability = float(
            classification_pipeline.predict_proba(input_df)[0, 1]
        )

        # Apply selected probability threshold
        high_risk_flag = (
            high_risk_probability >= CLASSIFICATION_THRESHOLD
        )

        # Business review priority
        review_priority = get_review_priority(
            high_risk_probability
        )

        return PredictionOutput(
            estimated_accident_risk=estimated_risk,
            high_risk_probability=high_risk_probability,
            high_risk_flag=high_risk_flag,
            review_priority=review_priority,
            classification_threshold=CLASSIFICATION_THRESHOLD,
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )