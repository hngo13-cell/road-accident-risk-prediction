# Feedback and Revision Log

This log summarizes how feedback from P1 and P2 was addressed in the final project delivery and identifies where the revised evidence can be found.

| Stage | Feedback / Issue | Revision Made | Final Evidence |
|---|---|---|---|
| P1 | Peer validation form was not located during the initial review. | Confirmed that the completed peer validation form had been included with the P1 submission and verified that the file link opened correctly. | P1 submission and validation form |
| P2 | Peer validation forms were not located during the initial review. | Confirmed that two completed P2 validation forms were included, one for macOS and one for Windows, and verified that both files opened correctly. | P2 submission and validation forms |
| P2 | Reproducibility and project handoff were reviewed. | Finalized the README with environment setup, dependency installation, notebook execution order, expected outputs, Streamlit instructions, and saved-artifact usage. | `README.md`, `requirements.txt`, `artifacts/` |
| P2 | Final project should provide complete rendered outputs. | Added HTML-rendered notebook outputs so reviewers can inspect the completed analysis without rerunning the notebooks. | `reports/html/` |
| P2 | Advanced reproducibility / deployment could be extended. | Added a FastAPI prediction service that loads the saved model artifacts, validates input, and exposes model predictions through a `POST /predict` endpoint without retraining. | `api/main.py`, README FastAPI section |
| P2 | Data-to-action workflow should distinguish completed work from future monitoring and retraining. | Updated the pipeline visual to show completed modeling and decision-support steps separately from future review outcomes, monitoring, validation, and retraining. | Final report Figure 1 |
| P2 | Classification thresholds should be clearly explained. | Clarified the difference between the high-risk target definition (`accident_risk >= 0.46`) and the selected classification probability threshold (`0.40`). | Final report Sections 6.2 and 7.2 |
| Final | Repository structure changed during final preparation. | Updated the repository organization and documentation to include FastAPI, rendered HTML outputs, final deliverables, figures, and tables. | `README.md`, Appendix B |

The final submission incorporates the above revisions while preserving the validated model results and stakeholder recommendation from P2.