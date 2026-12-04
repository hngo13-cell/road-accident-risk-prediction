# Feedback and Revision Log

This log documents how feedback and validation findings from earlier project stages were addressed in the final project.

| Stage | Feedback / Issue | Revision Made | Final Evidence |
|---|---|---|---|
| P1 | Initial submission did not include all required validation evidence. | Completed the required validation process and ensured the project materials and repository were available for independent review. | P1 submission materials and repository history |
| P1 | Project framing needed to clearly connect the analytics work to a practical stakeholder decision. | Refined the project around transportation-safety screening and prioritization, with the decision focused on which road-condition observations should receive earlier professional review. | `Final Report.pdf`, Section 2 |
| P2 | Reproducibility and independent validation needed to be demonstrated more clearly. | Organized the analysis into reproducible notebooks, maintained a reusable train-validation split, documented dependencies, and provided setup and execution instructions. | `README.md`, `requirements.txt`, `notebooks/`, `src/data_split.py` |
| P2 | Final classification decisions needed to clearly distinguish the high-risk target definition from the probability threshold. | Documented the training-derived high-risk cutoff of `0.46` separately from the selected Logistic Regression probability threshold of `0.40`. | `02_model_development.ipynb`, `03_final_model.ipynb`, `Final Report.pdf` |
| P2 | Classification performance needed to support the road-safety screening objective. | Evaluated probability thresholds from `0.20` to `0.80` and selected `0.40`, which increased recall and reduced false negatives while maintaining the highest F1 score among the tested thresholds. | `02_model_development.ipynb`, `03_final_model.ipynb`, `reports/html/`, `Final Report.pdf` |
| Final Delivery | Reproducibility instructions needed to be clear enough for an independent reviewer. | Updated `README.md` with environment setup, notebook execution order, rendered HTML locations, Streamlit instructions, FastAPI startup steps, and copyable API test examples. | `README.md` |
| Final Delivery | Final report figures and model results needed to match the executed notebooks. | Rechecked regression and classification results, updated the regression validation visualization, and verified that the final report uses the selected `0.40` classification threshold and final confusion-matrix results. | `02_model_development.ipynb`, `03_final_model.ipynb`, `reports/html/`, `Final Report.pdf` |
| Final Delivery | The stakeholder presentation needed to fit the five-minute presentation window and focus on the strongest project findings. | Reduced the presentation to nine slides, simplified the data-to-decision workflow, emphasized threshold optimization, and used the batch-prioritization results view to demonstrate practical stakeholder value. | `Road_Accident_Risk_Presentation.pptx` |
| Final Delivery | The project needed a clear connection between model results and a usable decision-support workflow. | Developed a Streamlit application supporting single-observation scoring and batch prioritization, including review-priority categories and probability-based ranking. | `app/app.py`, `Road_Accident_Risk_Presentation.pptx`, `Final Report.pdf` |
| Final Delivery | Advanced deployment evidence should be reproducible from the repository. | Added and documented a FastAPI service that loads the saved model artifacts and exposes predictions through `/predict`. | `api/main.py`, `README.md`, `requirements.txt` |
| Final Delivery | FastAPI needed to clearly handle both valid and invalid project input. | Verified that valid requests return HTTP `200` with model predictions and invalid numeric inputs are rejected with HTTP `422` through Pydantic validation. | `api/main.py`, `README.md`, FastAPI `/docs` testing |
| Final Delivery | Saved analytics artifacts needed to be reusable without retraining. | Reloaded the saved regression pipeline, classification pipeline, and classification metadata and verified that predictions, classes, and probabilities match the original in-memory models. | `03_final_model.ipynb`, `artifacts/`, `Final Report.pdf` |

## Final Validation

The final repository is intended to be independently reproduced using the instructions in `README.md`.

A newly completed Final Project Assignment Validation form should document the peer's final reproduction results and any additional issues identified before submission.
