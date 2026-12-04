# Road Accident Risk Prediction and Safety Prioritization

A proof-of-concept analytics project that uses roadway, environmental, temporal, and historical conditions to estimate accident risk and prioritize higher-risk observations for transportation-safety review.

The project includes:

- **Multiple Linear Regression** for continuous accident-risk estimation
- **Logistic Regression** for high-risk screening
- A **Streamlit application** for single-observation screening and batch CSV prioritization
- A **FastAPI service** for programmatic model inference

> **Note:** This project uses a synthetic Kaggle dataset and is intended for analytical demonstration and decision support only. It is not a production transportation-engineering system.

---
## Data Source

Synthetic dataset from the Kaggle competition [Predicting Road Accident Risk](https://www.kaggle.com/competitions/playground-series-s5e10).
---

## Repository Structure

```text
road-accident-risk-prediction/
├── api/
│   └── main.py
├── app/
│   └── app.py
├── artifacts/
│   ├── classification_metadata.joblib
│   ├── classification_pipeline.joblib
│   └── regression_pipeline.joblib
├── data/
│   ├── batch_test_sample.csv
│   ├── sample_submission.csv
│   ├── test.csv
│   └── train.csv
├── deliverables/
│   ├── feedback_revision_log.md
│   ├── Final Report.pdf
│   ├── P1.pdf
│   ├── P2.pdf
│   └── Road_Accident_Risk_Presentation.pptx
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_development.ipynb
│   └── 03_final_model.ipynb
├── reports/
│   ├── figures/
│   ├── tables/
│   └── html/
│       ├── 01_eda.html
│       ├── 02_model_development.html
│       └── 03_final_model.html
├── src/
│   └── data_split.py
├── .gitignore
├── README.md
└── requirements.txt
```

The dataset, fitted model artifacts, rendered notebook outputs, and project deliverables are included in the repository.

No additional dataset download is required.

---

## Setup

Clone the repository:

```bash
git clone https://github.com/hngo13-cell/road-accident-risk-prediction.git
cd road-accident-risk-prediction
```

Create a virtual environment.

### Windows

```powershell
python -m venv venv
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing the Analysis

Run the notebooks in this order:

```text
1. notebooks/01_eda.ipynb
2. notebooks/02_model_development.ipynb
3. notebooks/03_final_model.ipynb
```

From the project root:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_model_development.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_final_model.ipynb
```

The notebooks cover:

- Dataset audit and exploratory analysis
- Train-validation splitting and preprocessing
- Regression and classification baselines
- Multiple Linear Regression
- Logistic Regression
- Classification-threshold evaluation
- Final model evaluation
- Saving and verifying fitted model artifacts

Rendered notebook outputs are available in:

```text
reports/html/
```

These HTML files allow the completed analysis and outputs to be reviewed without rerunning the notebooks.

---

## Saved Model Artifacts

The final fitted artifacts are stored in:

```text
artifacts/
├── regression_pipeline.joblib
├── classification_pipeline.joblib
└── classification_metadata.joblib
```

The metadata file stores the high-risk target cutoff and selected classification probability threshold used by the final workflow.

The saved artifacts were reloaded and verified to reproduce the original model outputs.

---

## Running the Streamlit Application

The saved model artifacts are already included, so the application can run without retraining.

From the project root:

```bash
python -m streamlit run app/app.py
```

Streamlit will display a local URL in the terminal, typically:

```text
http://localhost:8501
```

The application supports:

### Single Observation

Enter one road-condition profile and receive:

- Estimated accident risk
- High-risk probability
- High-risk flag
- Review-priority category

### Batch CSV Prioritization

Upload multiple observations in CSV format. The application:

- Validates the uploaded data
- Scores each observation
- Calculates high-risk probability
- Assigns review priority
- Ranks higher-risk observations first
- Allows the prioritized results to be downloaded

A sample batch file is included at:

```text
data/batch_test_sample.csv
```

The review-priority categories are illustrative screening rules and are not validated transportation-engineering thresholds.

---

## FastAPI Prediction Service

The project also includes a FastAPI service for accessing the saved regression and classification models programmatically.

The API loads the existing fitted artifacts from the `artifacts/` directory and does not retrain the models when a request is submitted.

### Start the API

From the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

If the server starts successfully, the terminal should indicate that Uvicorn is running on:

```text
http://127.0.0.1:8000
```

### Open the Interactive API Documentation

Open the following URL in a browser:

```text
http://127.0.0.1:8000/docs
```

FastAPI provides an interactive Swagger interface where requests can be tested directly.

Available endpoints:

```text
GET  /
GET  /health
POST /predict
```

---

### `GET /health`

Use this endpoint to confirm that the API is running and that the model artifacts were loaded successfully.

In Swagger:

1. Open `GET /health`
2. Click **Try it out**
3. Click **Execute**

---

### `POST /predict`

The `/predict` endpoint accepts one road-condition observation and returns model predictions.

In Swagger:

1. Open `POST /predict`
2. Click **Try it out**
3. Replace the request body with the example below
4. Click **Execute**

Example request:

```json
{
  "road_type": "highway",
  "num_lanes": 1,
  "curvature": 0.09,
  "speed_limit": 45,
  "lighting": "dim",
  "weather": "rainy",
  "road_signs_present": false,
  "public_road": false,
  "time_of_day": "afternoon",
  "holiday": true,
  "school_season": false,
  "num_reported_accidents": 2
}
```

A successful request returns HTTP `200` with fields such as:

```json
{
  "estimated_accident_risk": 0.2061,
  "high_risk_probability": 0.0017,
  "high_risk_flag": false,
  "review_priority": "LOW",
  "classification_threshold": 0.4
}
```

Prediction values may contain additional decimal places depending on the API response.

---

### Test the API from PowerShell

The same endpoint can also be tested from PowerShell.

```powershell
$body = @{
    road_type = "highway"
    num_lanes = 1
    curvature = 0.09
    speed_limit = 45
    lighting = "dim"
    weather = "rainy"
    road_signs_present = $false
    public_road = $false
    time_of_day = "afternoon"
    holiday = $true
    school_season = $false
    num_reported_accidents = 2
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

---

### Test with `curl`

If `curl` is available:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "road_type": "highway",
    "num_lanes": 1,
    "curvature": 0.09,
    "speed_limit": 45,
    "lighting": "dim",
    "weather": "rainy",
    "road_signs_present": false,
    "public_road": false,
    "time_of_day": "afternoon",
    "holiday": true,
    "school_season": false,
    "num_reported_accidents": 2
  }'
```

---

## Project Deliverables

Project deliverables are stored in:

```text
deliverables/
```

Current files include:

```text
feedback_revision_log.md
Final Report.pdf
P1.pdf
P2.pdf
Road_Accident_Risk_Presentation.pptx
```

Detailed methodology, model evaluation, results, limitations, and recommendations are documented in **Final Report.pdf**.

---

## Troubleshooting

### `jupyter` is not recognized

Make sure the virtual environment is activated, then run:

```bash
pip install -r requirements.txt
```

### `streamlit` is not recognized

Run:

```bash
python -m streamlit run app/app.py
```

### `uvicorn` is not recognized

Run:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Model artifact error

Confirm that these files exist:

```text
artifacts/regression_pipeline.joblib
artifacts/classification_pipeline.joblib
artifacts/classification_metadata.joblib
```

If they are missing, rerun:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_final_model.ipynb
```

---

## Author

**Anh Ngo**  
MSBA 265 – Special Analytics Topics  
University of the Pacific
