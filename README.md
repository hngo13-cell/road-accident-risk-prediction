# Road Accident Risk Prediction and Safety Prioritization

A proof-of-concept analytics project that uses roadway, environmental, temporal, and historical conditions to estimate accident risk and prioritize higher-risk observations for transportation-safety review.

The project includes:

- **Multiple Linear Regression** for continuous accident-risk estimation
- **Logistic Regression** for high-risk screening
- A **Streamlit application** for single-observation and batch prioritization
- A **FastAPI service** for programmatic model inference

> **Note:** This project uses a synthetic Kaggle dataset and is intended for analytical demonstration and decision support only.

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

The dataset, saved model artifacts, rendered notebook outputs, and project deliverables are included in the repository. No additional dataset download is required.

---

## Setup

Clone the repository:

```bash
git clone https://github.com/hngo13-cell/road-accident-risk-prediction.git
cd road-accident-risk-prediction
```

Create a virtual environment:

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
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

- Data audit and exploratory analysis
- Train-validation splitting and preprocessing
- Regression and classification model development
- Classification-threshold evaluation
- Final model evaluation
- Saving and verifying fitted model artifacts

Rendered notebook outputs are available in:

```text
reports/html/
```

---

## Saved Model Artifacts

The fitted models are stored in:

```text
artifacts/
├── regression_pipeline.joblib
├── classification_pipeline.joblib
└── classification_metadata.joblib
```

The metadata file stores the high-risk target cutoff and selected classification probability threshold used by the final workflow.

The saved artifacts were reloaded and verified to reproduce the model outputs.

---

## Streamlit Application

Run the application from the project root:

```bash
python -m streamlit run app/app.py
```

The application supports:

- **Single Observation** screening
- **Batch CSV Prioritization**

A sample batch file is available at:

```text
data/batch_test_sample.csv
```

The application assigns illustrative review-priority categories and ranks observations using predicted high-risk probability.

These categories are intended for screening only and are not validated transportation-engineering thresholds.

---

## FastAPI Service

Start the API from the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

```text
GET  /
GET  /health
POST /predict
```

The API loads the saved model artifacts and returns model predictions without retraining.

---

## Project Deliverables

Final project materials are stored in:

```text
deliverables/
```

Current deliverables include:

```text
feedback_revision_log.md
Final Report.pdf
P1.pdf
P2.pdf
Road_Accident_Risk_Presentation.pptx
```

Detailed methodology, evaluation results, model metrics, limitations, and recommendations are documented in **Final Report.pdf**.

---

## Author

**Anh Ngo**  
MSBA 265 – Special Analytics Topics  
University of the Pacific
