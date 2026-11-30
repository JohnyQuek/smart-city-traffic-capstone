"""Task 6.1: register model versions in the MLflow Model Registry.

Each supervised model logged by train_supervised.py becomes a numbered version
of a registered model. The best version of each is given the alias
'champion', which is the version the FastAPI deployment loads.
"""

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

import tracking

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
LOG_PATH = PART3_DIR / "register_models.log"
VERSIONS_PATH = PART3_DIR / "models" / "model_versions.csv"
CHAMPION_ALIAS = "champion"

# registered name: (experiment, logged model names in version order, metric, higher is better)
REGISTRY = {
    "traffic_volume_regressor": (
        tracking.REGRESSION_EXPERIMENT,
        ["linear_regression", "random_forest_regressor"], "mae", False),
    "traffic_high_risk_classifier": (
        tracking.CLASSIFICATION_EXPERIMENT,
        ["logistic_regression", "random_forest_classifier"], "f1", True),
}


def setup_logging(debug=False):
    """Send log records to the console and to register_models.log."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.addHandler(console_handler)
    root.addHandler(file_handler)
    logging.captureWarnings(True)


def latest_logged_models(experiment_name):
    """Most recent logged model for each model name in an experiment."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found; "
                         "run train_supervised.py first")
    models = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        order_by=[{"field_name": "creation_time", "ascending": False}],
        output_format="list")
    latest = {}
    for model in models:
        latest.setdefault(model.name, model)
    return latest


def register_versions(client, registered_name, experiment, model_names, metric):
    """Register each logged model once; skip ones already registered."""
    logged = latest_logged_models(experiment)
    existing = {v.run_id: v for v in client.search_model_versions(
        f"name='{registered_name}'")}
    versions = []
    for model_name in model_names:
        model = logged.get(model_name)
        if model is None:
            logger.warning("No logged model '%s' in '%s'; skipped", model_name, experiment)
            continue
        if model.source_run_id in existing:
            version = existing[model.source_run_id]
            logger.info("%s already registered as %s v%s", model_name,
                        registered_name, version.version)
        else:
            version = mlflow.register_model(f"models:/{model.model_id}", registered_name)
            logger.info("Registered %s as %s v%s", model_name,
                        registered_name, version.version)
        metrics = {m.key: m.value for m in model.metrics}
        versions.append({"registered_model": registered_name,
                         "version": int(version.version),
                         "model": model_name, "run_id": model.source_run_id,
                         **metrics, "selection_metric": metric})
    return versions


def set_champion(client, registered_name, versions, metric, higher_is_better):
    """Give the alias 'champion' to the best version by the selection metric."""
    best = (max if higher_is_better else min)(versions, key=lambda v: v[metric])
    client.set_registered_model_alias(registered_name, CHAMPION_ALIAS, best["version"])
    logger.info("%s: alias '%s' -> v%s (%s, %s=%.3f)", registered_name,
                CHAMPION_ALIAS, best["version"], best["model"], metric, best[metric])
    for version in versions:
        version["alias"] = CHAMPION_ALIAS if version is best else ""


def parse_args():
    parser = argparse.ArgumentParser(description="Task 6.1 model versioning.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        tracking.setup_mlflow()
        client = MlflowClient()
        rows = []
        for name, (experiment, model_names, metric, higher) in REGISTRY.items():
            versions = register_versions(client, name, experiment, model_names, metric)
            set_champion(client, name, versions, metric, higher)
            rows += versions
        table = pd.DataFrame(rows).round(3)
        table.to_csv(VERSIONS_PATH, index=False)
        logger.info("Saved model version table to %s", VERSIONS_PATH)
    except Exception:
        logger.error("Model registration could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()