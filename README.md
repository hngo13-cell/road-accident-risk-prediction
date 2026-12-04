# Road Accident Risk Prediction and Safety Prioritization

A proof-of-concept analytics project that uses roadway, environmental, temporal, and historical conditions to estimate accident risk and prioritize higher-risk observations for transportation-safety review.

The project includes:

- **Multiple Linear Regression** for continuous accident-risk estimation
- **Logistic Regression** for high-risk screening
- A **Streamlit application** for single-observation screening and batch CSV prioritization
- A **FastAPI service** for programmatic model inference

> **Note:** This project uses a synthetic Kaggle dataset and is intended for analytical demonstration and decision support only. It is not a production transportation-engineering system.

---

## Repository Structure

```text
road-accident-risk-prediction/
├── api/
│   └── main.py
│
├── app/
│   └── app.py
│
├── artifacts/
│   ├── classification_metadata.joblib
│   ├── classification_pipeline.joblib
│   └── regression_pipeline.joblib
│
├── data/
│   ├── batch_test_sample.csv
│   ├── sample_submission.csv
│   ├── test.csv
│   └── train.csv
│
├── deliverables/
│   ├── feedback_revision_log.md
│   ├── Final Report.pdf
│   ├── P1.pdf
│   ├── P2.pdf
│   └── Road_Accident_Risk_Presentation.pptx
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_development.ipynb
│   └── 03_final_model.ipynb
│
├── reports/
│   ├── figures/
│   ├── tables/
│   └── html/
│       ├── 01_eda.html
│       ├── 02_model_development.html
│       └── 03_final_model.html
│
├── src/
│   └── data_split.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

The repository includes the dataset, fitted model artifacts, analysis notebooks, rendered outputs, project deliverables, and application code.

No additional dataset download is required.

---

# Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/hngo13-cell/road-accident-risk-prediction.git
cd road-accident-risk-prediction
```

---

## 2. Create a Virtual Environment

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

---

## 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

The project dependencies include:

```text
numpy
pandas
matplotlib
scikit-learn
joblib
notebook
streamlit
fastapi
uvicorn
```

---

# Dataset

The required dataset files are included in:

```text
data/
├── batch_test_sample.csv
├── sample_submission.csv
├── test.csv
└── train.csv
```

The main analysis uses:

```text
data/train.csv
data/test.csv
```

`batch_test_sample.csv` is provided for testing the Streamlit batch-prioritization workflow.

The labeled training dataset contains **517,754 observations and 14 columns**. The separate Kaggle test dataset contains **172,585 observations and 13 columns**.

The modeling target is:

```text
accident_risk
```

The target is a continuous value between 0 and 1.

---

# VS Code Setup

When using VS Code notebooks, select the project's virtual environment:

```text
Select Kernel
→ Python Environments
→ venv
```

Verify the active Python environment with:

```bash
python -c "import sys; print(sys.executable)"
```

---

# Reproducing the Analysis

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

### Notebook Purpose

**`01_eda.ipynb`**

- Audits the dataset
- Reviews predictor distributions and relationships
- Checks missing values and duplicate rows
- Reviews numeric, categorical, and Boolean predictors
- Establishes the reproducible train-validation split

**`02_model_development.ipynb`**

- Builds regression and classification baselines
- Performs preprocessing and one-hot encoding
- Fits Multiple Linear Regression
- Fits Logistic Regression
- Evaluates regression and classification performance
- Evaluates probability thresholds for high-risk screening
- Generates model-development figures and tables

**`03_final_model.ipynb`**

- Implements the selected final workflow
- Uses the selected classification probability threshold of `0.40`
- Generates final evaluation outputs
- Saves fitted model artifacts
- Reloads and verifies the saved artifacts

---

# Rendered HTML Outputs

Rendered notebook outputs are stored in:

```text
reports/html/
├── 01_eda.html
├── 02_model_development.html
└── 03_final_model.html
```

These files allow reviewers to inspect the completed analysis, code, figures, tables, and outputs without rerunning the notebooks.

To regenerate the HTML files:

```bash
python -m jupyter nbconvert --to html notebooks/01_eda.ipynb --output-dir reports/html
python -m jupyter nbconvert --to html notebooks/02_model_development.ipynb --output-dir reports/html
python -m jupyter nbconvert --to html notebooks/03_final_model.ipynb --output-dir reports/html
```

---

# Generated Outputs

Generated analysis outputs are stored in:

```text
reports/
├── figures/
├── tables/
└── html/
```

The repository already includes these outputs for inspection.

Running the notebooks again may regenerate or overwrite figures and tables.

---

# Model Results

## Multiple Linear Regression

Validation performance:

```text
RMSE: 0.0735
MAE:  0.0583
R²:   0.8042
```

The regression model substantially outperformed the mean-prediction baseline.

## Logistic Regression

High-risk observations are defined using the training-set 75th percentile of `accident_risk`:

```text
High-risk target cutoff: accident_risk >= 0.46
```

The selected classification probability threshold is:

```text
0.40
```

Final validation performance at the selected threshold:

```text
Accuracy:  0.8925
Precision: 0.7732
Recall:    0.8060
F1:        0.7893
```

Final validation confusion matrix:

```text
TN = 71,560
FP = 6,117
FN = 5,019
TP = 20,855
```

The `0.40` probability threshold was selected because it provided the highest F1 score among the tested thresholds while increasing recall above 80%.

---

# Saved Model Artifacts

The final fitted artifacts are stored in:

```text
artifacts/
├── regression_pipeline.joblib
├── classification_pipeline.joblib
└── classification_metadata.joblib
```

`classification_metadata.joblib` stores:

```text
High-risk target cutoff: 0.46
Classification probability threshold: 0.40
```

The saved artifacts were reloaded and verified to reproduce the original model predictions, classification probabilities, and final classifications.

---

# Running the Streamlit Application

The saved artifacts are already included, so the application can run without retraining.

From the project root:

```bash
streamlit run app/app.py
```

Alternatively:

```bash
python -m streamlit run app/app.py
```

The application supports:

- **Single Observation**
- **Batch CSV Prioritization**

---

# Batch CSV Input

A sample batch file is included at:

```text
data/batch_test_sample.csv
```

Required columns:

```text
road_type
num_lanes
curvature
speed_limit
lighting
weather
road_signs_present
public_road
time_of_day
holiday
school_season
num_reported_accidents
```

The batch output includes:

```text
priority_rank
estimated_accident_risk
high_risk_probability
high_risk_flag
review_priority
```

Observations are ranked using predicted high-risk probability.

---

# Review Priority

The Streamlit application uses the following illustrative review-priority categories:

```text
HIGH      probability >= 0.75
MEDIUM    0.40 <= probability < 0.75
LOW       probability < 0.40
```

The `0.40` cutoff is the selected classification probability threshold.

The `0.75` HIGH-priority cutoff is an illustrative business rule and is **not** a validated transportation-engineering threshold.

The application is intended to support screening and prioritization. It should not replace professional transportation-safety or engineering review.

---

# FastAPI Prediction Service

The project also includes a FastAPI service that exposes the saved regression and classification models through a REST API.

Start the API from the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then open the interactive API documentation in a browser:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

```text
GET  /
GET  /health
POST /predict
```

### `GET /health`

Checks that the API is running and that the saved model artifacts were loaded successfully.

### `POST /predict`

Accepts one road-condition observation and returns:

```text
estimated_accident_risk
high_risk_probability
high_risk_flag
review_priority
classification_threshold
```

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

Example successful response fields include:

```text
estimated_accident_risk
high_risk_probability
high_risk_flag
review_priority
classification_threshold
```

The service was tested through FastAPI's interactive documentation interface, and valid requests returned HTTP `200` responses with model predictions.

The API loads the existing fitted artifacts and does not retrain the models when a request is submitted.

---

# Project Deliverables

Project deliverables are stored in:

```text
deliverables/
```

Current repository deliverables include:

```text
feedback_revision_log.md
Final Report.pdf
P1.pdf
P2.pdf
Road_Accident_Risk_Presentation.pptx
```

`feedback_revision_log.md` documents how feedback and validation findings from earlier project stages were addressed in the final project.

Any completed Assignment Validation form required for course submission should also be submitted according to the course instructions.

---

# Reproducibility

A reviewer can reproduce the project by:

1. Cloning the repository
2. Creating and activating a Python virtual environment
3. Installing `requirements.txt`
4. Running the three notebooks in order
5. Reviewing the generated HTML outputs
6. Launching the Streamlit application
7. Starting the FastAPI service

The saved fitted artifacts can also be loaded directly to generate predictions without retraining the models.

---

# Troubleshooting

### `jupyter` is not recognized

Make sure the virtual environment is activated and run:

```bash
pip install -r requirements.txt
```

Or execute Jupyter through Python:

```bash
python -m jupyter --version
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