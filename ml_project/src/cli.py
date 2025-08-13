from __future__ import annotations

from pathlib import Path

import typer
import yaml

from ml_project.src import train as train_mod

app = typer.Typer(add_completion=False)


@app.command(help="Train a model using a YAML config.")
def train(
    config: Path = typer.Option(
        ..., "--config", "-c", exists=True, readable=True, help="Path to YAML config"
    )
):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    train_block = cfg.get("train") or {}
    grid_block = cfg.get("grid") or {}
    scoring_block = cfg.get("scoring") or {}

    train_mod.train_run(
        test_size=train_block.get("test_size"),
        random_state=train_block.get("random_state"),
        include_svc_proba=grid_block.get("include_svc_proba", True),
        include_calibrated_svc=grid_block.get("include_calibrated_svc", True),
        include_rf=grid_block.get("include_rf", True),
        calibration_method=grid_block.get("calibration_method", "sigmoid"),
        scoring_mode=scoring_block.get("scoring_mode", "both"),
        refit_metric=scoring_block.get("refit_metric", "nll"),
    )


@app.command(help="Serve the FastAPI app.")
def api(port: int = typer.Option(8000, "--port", "-p")):
    import uvicorn

    uvicorn.run("ml_project.src.app:app", host="0.0.0.0", port=port, reload=True)


@app.command(help="Generate comparison plots from cv_results.")
def plot():
    import subprocess

    subprocess.run(["python", "-m", "ml_project.src.plot_cv"], check=True)
    subprocess.run(["python", "-m", "ml_project.src.plot_svc_heatmap"], check=True)


@app.command(help="Launch the MLflow UI.")
def mlflow_ui(port: int = 5000):
    import subprocess

    subprocess.run(
        ["mlflow", "ui", "--backend-store-uri", "mlruns", "--port", str(port)], check=True
    )


if __name__ == "__main__":
    app()
