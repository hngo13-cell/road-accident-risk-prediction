# Feedback and Revision Log

This log documents how project feedback and final-delivery improvements were incorporated into the completed project.

| Stage | Feedback / Issue | Revision Made | Final Evidence |
|---|---|---|---|
| P1 | Project framing needed to clearly connect the analytics work to a practical stakeholder decision. | Refined the project around transportation-safety screening and prioritization, focusing on which road-condition observations should receive earlier professional review. | `Final Report.pdf`, Sections 1–2 |
| P2 | Reproducibility and project organization needed to be clear for independent review. | Organized the workflow into reproducible notebooks, maintained a reusable train-validation split, documented dependencies, and provided setup and execution instructions. | `README.md`, `requirements.txt`, `notebooks/`, `src/data_split.py` |
| P2 | The classification workflow needed to clearly distinguish the high-risk target definition from the classification probability threshold. | Documented the training-derived high-risk cutoff of `0.46` separately from the selected Logistic Regression probability threshold of `0.40`. | `02_model_development.ipynb`, `03_final_model.ipynb`, `Final Report.pdf` |
| P2 | Classification performance needed to better support the road-safety screening objective. | Evaluated probability thresholds from `0.20` to `0.80` and selected `0.40`, which increased recall and reduced false negatives while producing the highest F1 score among the tested thresholds. | `02_model_development.ipynb`, `03_final_model.ipynb`, `reports/html/`, `Final Report.pdf` |
| Final Delivery | Final report figures and reported model results needed to match the executed notebooks. | Rechecked regression and classification results, updated the regression validation visualization, and verified that the final report uses the selected `0.40` classification threshold and final confusion-matrix results. | `02_model_development.ipynb`, `03_final_model.ipynb`, `reports/html/`, `Final Report.pdf` |
| Final Delivery | The stakeholder presentation needed to fit the five-minute presentation window and focus on the strongest project findings. | Reduced the presentation to nine slides, simplified the data-to-decision workflow, emphasized threshold optimization, and used the batch-prioritization results view to demonstrate practical stakeholder value. | `Road_Accident_Risk_Presentation.pptx` |
| Final Delivery | The project needed a clear connection between model results and a usable decision-support workflow. | Developed a Streamlit application supporting single-observation scoring and batch prioritization with review-priority categories and probability-based ranking. | `app/app.py`, `Road_Accident_Risk_Presentation.pptx`, `Final Report.pdf` |
| Final Delivery | Advanced deployment evidence should be reproducible from the repository. | Added a FastAPI service that loads the saved model artifacts and exposes predictions through `/predict`. | `api/main.py`, `requirements.txt`, `Final Report.pdf` |
| Final Delivery | FastAPI needed to handle both valid and invalid project input clearly. | Verified that valid requests return HTTP `200` with model predictions and invalid numeric inputs are rejected with HTTP `422` through Pydantic validation. | `api/main.py`, FastAPI `/docs` testing |
| Final Delivery | Saved analytics artifacts needed to be reusable without retraining. | Reloaded the saved regression pipeline, classification pipeline, and classification metadata and verified that predictions, classes, and probabilities match the original in-memory models. | `03_final_model.ipynb`, `artifacts/`, `Final Report.pdf` |

## Final Validation

The final repository is prepared for independent peer reproduction using the instructions in `README.md`.
