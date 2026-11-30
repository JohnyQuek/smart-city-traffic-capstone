"""Task 1: train and compare supervised classification and regression models."""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_prep
import tracking

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
MODELS_DIR = PART3_DIR / "models"
LOG_PATH = PART3_DIR / "train_supervised.log"
METRICS_PATH = MODELS_DIR / "supervised_metrics.csv"
EXPERIMENTS = {
    "classification": tracking.CLASSIFICATION_EXPERIMENT,
    "regression": tracking.REGRESSION_EXPERIMENT,
}
RANDOM_STATE = 42


def setup_logging(debug=False):
    """Send log records to the console and to train_supervised.log."""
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
    # Route library warnings (e.g. from MLflow) into the log instead of stderr
    logging.captureWarnings(True)


def build_classifiers():
    """Baseline and ensemble models for the proxy high-risk label."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000,
                               random_state=RANDOM_STATE),
        ),
        "random_forest_classifier": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def build_regressors():
    """Baseline and ensemble models for hourly traffic volume."""
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=20,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def evaluate_classifier(model, X_test, y_test):
    """Return the five classification metrics required by the brief."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


def evaluate_regressor(model, X_test, y_test):
    """Return the two regression metrics required by the brief."""
    y_pred = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }


def split_params(train_df, test_df):
    """Data settings shared by every run, so runs can be compared fairly."""
    return {
        "n_features": len(data_prep.FEATURES),
        "test_size": data_prep.TEST_SIZE,
        "train_end": str(train_df["date_time"].max()),
        "test_start": str(test_df["date_time"].min()),
        "n_test_hours": len(test_df),
    }


def train_and_evaluate(models, task, target, evaluate, train_df, test_df):
    """Fit each model on the training period, score it on the test period
    and record the run in MLflow."""
    X_train, y_train = train_df[data_prep.FEATURES], train_df[target]
    X_test, y_test = test_df[data_prep.FEATURES], test_df[target]
    tracking.use_experiment(EXPERIMENTS[task])
    results = []
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            logger.info("Training %s (%s)", name, task)
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            logger.info("%s test metrics: %s", name,
                        ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

            estimator = model[-1] if hasattr(model, "steps") else model
            mlflow.log_param("model_type", type(estimator).__name__)
            mlflow.log_params(estimator.get_params())
            mlflow.log_params(split_params(train_df, test_df))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model, name=name,
                input_example=X_test.head(5).astype("float64"),
                skops_trusted_types=tracking.SKOPS_TRUSTED_TYPES,
            )
            logger.info("Logged %s run to MLflow experiment '%s'",
                        name, EXPERIMENTS[task])

        save_model(model, name)
        results.append({"task": task, "model": name, **metrics})
    return results


def save_model(model, name):
    """Save a fitted model to the models folder."""
    path = MODELS_DIR / f"{name}.joblib"
    try:
        joblib.dump(model, path, compress=3)
    except OSError:
        logger.error("Could not save model to %s", path, exc_info=True)
        raise
    logger.info("Saved model to %s", path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Task 1 supervised models.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        tracking.setup_mlflow()
        train_df, test_df = data_prep.prepare_data()
        results = train_and_evaluate(build_classifiers(), "classification",
                                     data_prep.CLASS_TARGET, evaluate_classifier,
                                     train_df, test_df)
        results += train_and_evaluate(build_regressors(), "regression",
                                      data_prep.REG_TARGET, evaluate_regressor,
                                      train_df, test_df)
        pd.DataFrame(results).round(3).to_csv(METRICS_PATH, index=False)
        logger.info("Saved metrics table to %s", METRICS_PATH)
    except Exception:
        logger.error("Training could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()