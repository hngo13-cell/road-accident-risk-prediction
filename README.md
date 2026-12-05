# Road Accident Risk Prediction and Safety Prioritization

A proof-of-concept analytics project that uses roadway, environmental, temporal, and historical conditions to estimate accident risk and prioritize higher-risk observations for transportation-safety review.

The project includes:

- **Multiple Linear Regression** for continuous accident-risk estimation
- **Logistic Regression** for high-risk screening
- A **Streamlit application** for single-observation screening and batch CSV prioritization
- A **FastAPI service** for programmatic model inference
- **Docker deployment** for reproducible FastAPI execution
- **Input drift monitoring** for lightweight MLOps monitoring

> **Note:** This project uses a synthetic Kaggle dataset and is intended for analytical demonstration and decision support only. It is not a production transportation-engineering system.

**Data Source:** Synthetic dataset from the Kaggle competition [Predicting Road Accident Risk](https://www.kaggle.com/competitions/playground-series-s5e10).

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
│   ├── drift_test_sample.csv
│   ├── sample_submission.csv
│   ├── test.csv
│   └── train.csv
├── deliverables/
│   ├── feedback_revision_log.md
│   ├── Final Report.pdf
│   ├── P1.pdf
│   ├── P2.pdf
│   └── Road_Accident_Risk_Presentation.pptx
├── monitoring/
│   ├── build_reference.py
│   ├── check_drift.py
│   ├── create_drift_sample.py
│   └── reference_profile.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_development.ipynb
│   └── 03_final_model.ipynb
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── html/
│   │   ├── 01_eda.html
│   │   ├── 02_model_development.html
│   │   └── 03_final_model.html
│   └── monitoring/
│       ├── batch_test_sample_drift_report.json
│       └── drift_test_sample_drift_report.json
├── src/
│   └── data_split.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

The dataset, fitted model artifacts, rendered notebook outputs, monitoring evidence, and project deliverables are included in the repository.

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

**Recommended local Python version: Python 3.13**

Check the active Python version:

```powershell
python --version
```

Create the virtual environment using the active Python installation:

```powershell
python -m venv venv
```

If multiple Python versions are installed and Python 3.13 is available, it can be selected explicitly with:

```powershell
py -3.13 -m venv venv
```

> **Note:** Python 3.13 is recommended for local reproduction. Package compatibility can vary by Python version and system architecture. If dependency installation fails with another Python version, use Python 3.13.

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Verify the active Python version:

```powershell
python --version
```

### macOS / Linux

Python 3.13 is recommended when available.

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

### Stop Streamlit

After testing the Streamlit application, return to the terminal where it is running and press:

```text
Ctrl + C
```

This stops the Streamlit server before continuing to another service.

---

## FastAPI Prediction Service

The project includes a FastAPI service for accessing the saved regression and classification models programmatically.

The API loads the existing fitted artifacts from the `artifacts/` directory and does not retrain the models when a request is submitted.

### Start the API

From the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

```text
GET  /
GET  /health
POST /predict
```

### Valid Prediction Example

Open `POST /predict` in Swagger, click **Try it out**, and use:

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

### Invalid Input Example

Change:

```json
"num_lanes": 1
```

to:

```json
"num_lanes": -1
```

Because `num_lanes` must be greater than or equal to `1`, the API rejects the request with HTTP `422` and a validation message identifying the invalid field.

This verifies that invalid project input is rejected before model inference.

### Stop FastAPI

After testing the FastAPI service, return to the terminal where Uvicorn is running and press:

```text
Ctrl + C
```

This stops the API server and releases port `8000`.

---

## Docker

The FastAPI service can also be run inside a Docker container with its dependencies and saved model artifacts.

> **Important:** Open **Docker Desktop** and wait until Docker is fully running before using the Docker commands below.

Also make sure any locally running FastAPI service using port `8000` has already been stopped with `Ctrl + C`.

### Build the Image

From the project root:

```bash
docker build -t road-risk-api .
```

### Run the Container

```bash
docker run --rm -p 8000:8000 road-risk-api
```

Open:

```text
http://127.0.0.1:8000/docs
```

The Dockerized service was verified with:

- `GET /docs` → HTTP `200`
- `GET /health` → HTTP `200`
- Valid `POST /predict` → HTTP `200`
- Invalid `POST /predict` → HTTP `422`

The Docker container loads the saved model artifacts and does not retrain the models.

### Stop the Docker Container

After testing the Dockerized API, return to the terminal where the container is running and press:

```text
Ctrl + C
```

Because the container is started with `--rm`, Docker stops and automatically removes the container when the process ends.

This also releases host port `8000` for later use.

### If Port 8000 Is Already in Use

If Docker returns:

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

first make sure any FastAPI process or Docker container using port `8000` has been stopped.

You can also run the container on another host port:

```bash
docker run --rm -p 8001:8000 road-risk-api
```

Then open:

```text
http://127.0.0.1:8001/docs
```

The Docker container still listens on port `8000` internally; only the local host port changes.

---

## MLOps Input Drift Monitoring

The project includes a lightweight monitoring workflow for detecting changes in incoming model inputs relative to the training data.

Monitoring is applied to the same 12 features used by the prediction workflow.

### Build the Training Reference Profile

Run:

```bash
python monitoring/build_reference.py
```

This creates:

```text
monitoring/reference_profile.json
```

The profile stores training-data reference statistics and categorical distributions.

### Run Drift Monitoring

To monitor the included batch sample:

```bash
python monitoring/check_drift.py data/batch_test_sample.csv
```

The monitor compares incoming observations with the training-data reference profile.

Each feature receives one of three statuses:

```text
OK
WARNING
DRIFT
```

The overall monitoring status is:

- **OK** — no monitored feature exceeds the warning threshold
- **MONITOR** — at least one feature exceeds a warning threshold but no feature exceeds a drift threshold
- **INVESTIGATE** — at least one feature exceeds a drift threshold

### Monitoring Thresholds

For numeric features, drift is measured using standardized mean shift:

```text
|incoming mean - training mean| / training standard deviation
```

Thresholds:

```text
< 0.25        OK
0.25 – <0.50  WARNING
>= 0.50       DRIFT
```

For categorical and boolean features, drift is measured using total variation distance between the incoming and training distributions.

Thresholds:

```text
< 0.10        OK
0.10 – <0.20  WARNING
>= 0.20       DRIFT
```

These thresholds are illustrative monitoring rules for this proof-of-concept and are not production transportation-engineering thresholds.

### Monitoring Example

Running:

```bash
python monitoring/check_drift.py data/batch_test_sample.csv
```

produced:

```text
Overall status: MONITOR
```

The 20-row sample contained several warning-level distribution changes, but no feature exceeded the project drift threshold.

A deliberately shifted dataset is also included to demonstrate drift detection:

```bash
python monitoring/check_drift.py data/drift_test_sample.csv
```

This produced:

```text
speed_limit    DRIFT
road_type      DRIFT
weather        DRIFT

Overall status: INVESTIGATE
```

When the status is `INVESTIGATE`, incoming data should be reviewed before relying on model predictions.

Monitoring reports are saved to:

```text
reports/monitoring/
```

including:

```text
batch_test_sample_drift_report.json
drift_test_sample_drift_report.json
```

The intentionally shifted sample can be regenerated with:

```bash
python monitoring/create_drift_sample.py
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

### Python version or environment issue

Check the active Python version:

```powershell
python --version
```

Create the virtual environment with:

```powershell
python -m venv venv
```

If multiple Python versions are installed and Python 3.13 is available, it can be selected explicitly:

```powershell
py -3.13 -m venv venv
```

If package installation fails because of Python-version or platform compatibility, Python 3.13 is recommended.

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

### Docker cannot start the API

Confirm that **Docker Desktop is open and fully running**, then rebuild:

```bash
docker build -t road-risk-api .
```

If port `8000` is already in use, stop the currently running FastAPI process or Docker container with `Ctrl + C`.

Alternatively, use another host port:

```bash
docker run --rm -p 8001:8000 road-risk-api
```

Then open:

```text
http://127.0.0.1:8001/docs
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

### Monitoring reference profile is missing

Run:

```bash
python monitoring/build_reference.py
```

Then rerun the drift monitor.

---

## Author

**Anh Ngo**  
MSBA 265 – Special Analytics Topics  
University of the Pacific
