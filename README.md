# Iris Classifier

End-to-end Iris classifier with cross-validated model selection (SVC-proba vs RandomForest), MLflow tracking, plots, FastAPI serving, and CI/testing.

## Quickstart

```bash
make install-dev
make train
make api  # open http://127.0.0.1:8000/docs
