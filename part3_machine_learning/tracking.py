"""Shared MLflow set-up for the Part 3 training scripts (Task 4)."""

import logging
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)

MLFLOW_DIR = Path(__file__).resolve().parent / "mlflow"
MLFLOW_DB_PATH = MLFLOW_DIR / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = MLFLOW_DIR / "artifacts"

CLASSIFICATION_EXPERIMENT = "traffic_high_risk_classification"
REGRESSION_EXPERIMENT = "traffic_volume_regression"

# Tree models we trained ourselves; tells skops (MLflow's sklearn model format)
# they are safe to load. Same setting as the Week 27 MLflow notebook.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def setup_mlflow():
    """Point MLflow at a local SQLite tracking store inside the repo."""
    MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.WARNING)
    logger.info("MLflow tracking store: %s", MLFLOW_DB_PATH)


def use_experiment(experiment_name):
    """Create the experiment on first use, storing its artifacts in the repo."""
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=(MLFLOW_ARTIFACTS_DIR / experiment_name).as_uri(),
        )
        logger.info("Created MLflow experiment '%s'", experiment_name)
    mlflow.set_experiment(experiment_name)