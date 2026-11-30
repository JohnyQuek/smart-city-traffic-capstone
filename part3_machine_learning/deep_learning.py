"""Task 3: LSTM for traffic volume, explained with SHAP on a comparable tree model."""

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up notes

import joblib
import keras
import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

import data_prep
import tracking

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
MODELS_DIR = PART3_DIR / "models"
OUTPUT_DIR = PART3_DIR / "outputs" / "task3_deep_learning"
LOG_PATH = PART3_DIR / "deep_learning.log"
LSTM_PATH = MODELS_DIR / "lstm_traffic_volume.keras"
RF_PATH = MODELS_DIR / "random_forest_regressor.joblib"
RANDOM_STATE = 42

# LSTM settings
WINDOW = 24  # hours of history used to predict the next hour
SEQUENCE_FEATURES = [
    "traffic_volume", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_holiday", "temp_celsius", "is_precipitation", "is_low_visibility",
    "weather_Snow",
]
LSTM_UNITS = 64
DENSE_UNITS = 32
MAX_EPOCHS = 30
BATCH_SIZE = 64
PATIENCE = 3
VALIDATION_SPLIT = 0.1

# SHAP settings
SHAP_SAMPLE = 500  # test hours explained (TreeExplainer takes ~25 s for 500)
TOP_FEATURES_SHOWN = 12


def setup_logging(debug=False):
    """Send log records to the console and to deep_learning.log."""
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
    for noisy in ("matplotlib", "tensorflow", "absl", "shap"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.captureWarnings(True)


def save_figure(fig, filename):
    """Save a figure to the Task 3 output folder and close it."""
    path = OUTPUT_DIR / filename
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save figure to %s", path, exc_info=True)
        raise
    finally:
        plt.close(fig)
    logger.info("Saved figure to %s", path)


class EpochLogger(keras.callbacks.Callback):
    """Report training progress through logging instead of Keras's printout,
    and record each epoch's loss in MLflow so the training curve is tracked."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get("loss", float("nan"))
        val_loss = logs.get("val_loss", float("nan"))
        logger.info("Epoch %s: loss=%.4f, val_loss=%.4f", epoch + 1, loss, val_loss)
        mlflow.log_metrics({"train_loss": loss, "val_loss": val_loss}, step=epoch + 1)


# ---------- LSTM ----------

def build_windows(df, train_end):
    """Turn the hourly series into (24-hour history, next-hour volume) pairs.

    A window is kept only if all 25 hours are consecutive, so the LSTM never
    learns across a gap in the data (e.g. Sep 2014 - May 2015).
    """
    df = df.sort_values("date_time").reset_index(drop=True)
    scaler = StandardScaler().fit(df.loc[df["date_time"] <= train_end, SEQUENCE_FEATURES])
    X_all = scaler.transform(df[SEQUENCE_FEATURES]).astype("float32")

    hour_gaps = df["date_time"].diff().dt.total_seconds().div(3600)
    is_next_hour = (hour_gaps == 1).astype(int).to_numpy()
    run = np.concatenate([[0], np.cumsum(is_next_hour[1:])])
    targets = np.arange(WINDOW, len(df))
    complete = targets[(run[targets] - run[targets - WINDOW]) == WINDOW]
    skipped = len(targets) - len(complete)
    if skipped:
        logger.warning("Skipped %s target hours whose previous %s hours contain a gap",
                       skipped, WINDOW)

    X = np.stack([X_all[i - WINDOW:i] for i in complete])
    windows = df.loc[complete, ["date_time", "traffic_volume"] + data_prep.FEATURES]
    windows = windows.reset_index(drop=True)
    windows["previous_hour_volume"] = df.loc[complete - 1, "traffic_volume"].to_numpy()
    is_train = (windows["date_time"] <= train_end).to_numpy()
    logger.info("Built %s windows of %s hours: %s train, %s test",
                len(windows), WINDOW, is_train.sum(), (~is_train).sum())
    return X, windows, is_train


def build_lstm(n_features):
    model = keras.Sequential([
        keras.Input(shape=(WINDOW, n_features)),
        keras.layers.LSTM(LSTM_UNITS),
        keras.layers.Dense(DENSE_UNITS, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_lstm(X_train, y_train):
    """Train on scaled targets; the last 10% of training windows is validation."""
    keras.utils.set_random_seed(RANDOM_STATE)
    y_mean, y_std = y_train.mean(), y_train.std()
    model = build_lstm(X_train.shape[2])
    logger.info("Training LSTM: %s units, up to %s epochs, early stopping patience %s",
                LSTM_UNITS, MAX_EPOCHS, PATIENCE)
    history = model.fit(
        X_train, (y_train - y_mean) / y_std,
        validation_split=VALIDATION_SPLIT, epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=PATIENCE,
                                                 restore_best_weights=True),
                   EpochLogger()],
    )
    logger.info("LSTM stopped after %s epochs", len(history.history["loss"]))
    return model, history, y_mean, y_std


def plot_training_curve(history):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["loss"], label="Training loss")
    ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set(title="LSTM training curve", xlabel="Epoch",
           ylabel="Mean squared error (scaled volume)")
    ax.legend()
    save_figure(fig, "01_lstm_training_curve.png")


def plot_actual_vs_predicted(test_windows):
    """One week of the test period: actual vs LSTM vs random forest."""
    week = test_windows[test_windows["date_time"] >= "2018-03-05"].head(168)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(week["date_time"], week["traffic_volume"], label="Actual", color="black")
    ax.plot(week["date_time"], week["lstm_prediction"], label="LSTM", alpha=0.8)
    ax.plot(week["date_time"], week["rf_prediction"], label="Random forest", alpha=0.8)
    ax.set(title="Actual vs predicted traffic volume (test week from 5 Mar 2018)",
           xlabel="Date", ylabel="Traffic volume (vehicles per hour)")
    ax.legend()
    fig.autofmt_xdate()
    save_figure(fig, "02_lstm_actual_vs_predicted.png")


def compare_models(test_windows):
    """Score all models on exactly the same test hours."""
    y = test_windows["traffic_volume"]
    rows = []
    for name, column in [("LSTM (24-hour history)", "lstm_prediction"),
                         ("Random forest (Task 1)", "rf_prediction"),
                         ("Naive: previous hour's volume", "previous_hour_volume")]:
        mae = mean_absolute_error(y, test_windows[column])
        r2 = r2_score(y, test_windows[column])
        rows.append({"model": name, "mae": round(mae, 1), "r2": round(r2, 3)})
        logger.info("%s: MAE=%.1f, R2=%.3f", name, mae, r2)
    comparison = pd.DataFrame(rows)
    path = OUTPUT_DIR / "lstm_comparison.csv"
    comparison.to_csv(path, index=False)
    logger.info("Saved comparison table to %s", path)
    return comparison


def lstm_params(train_end, test_start, n_test_hours):
    """Settings recorded in MLflow for the LSTM run."""
    return {
        "model_type": "LSTM", "window_hours": WINDOW,
        "n_sequence_features": len(SEQUENCE_FEATURES),
        "lstm_units": LSTM_UNITS, "dense_units": DENSE_UNITS,
        "max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE,
        "early_stopping_patience": PATIENCE, "validation_split": VALIDATION_SPLIT,
        "optimizer": "adam", "loss": "mse", "random_state": RANDOM_STATE,
        "train_end": str(train_end), "test_start": str(test_start),
        "n_test_hours": n_test_hours,
    }


def run_lstm(train_df, test_df, rf_model):
    df = pd.concat([train_df, test_df])
    train_end = train_df["date_time"].max()
    X, windows, is_train = build_windows(df, train_end)
    test_windows = windows[~is_train].copy()

    tracking.use_experiment(tracking.REGRESSION_EXPERIMENT)
    with mlflow.start_run(run_name="lstm"):
        mlflow.log_params(lstm_params(train_end, test_df["date_time"].min(),
                                      len(test_windows)))
        model, history, y_mean, y_std = train_lstm(
            X[is_train], windows.loc[is_train, "traffic_volume"].to_numpy("float32"))
        mlflow.log_metric("epochs_trained", len(history.history["loss"]))
        plot_training_curve(history)
        model.save(LSTM_PATH)
        logger.info("Saved LSTM model to %s", LSTM_PATH)

        test_windows["lstm_prediction"] = (
            model.predict(X[~is_train], verbose=0).ravel() * y_std + y_mean)
        test_windows["rf_prediction"] = rf_model.predict(test_windows[data_prep.FEATURES])
        comparison = compare_models(test_windows).set_index("model")
        lstm_row = comparison.loc["LSTM (24-hour history)"]
        mlflow.log_metrics({
            "mae": lstm_row["mae"], "r2": lstm_row["r2"],
            "rf_mae_same_hours": comparison.loc["Random forest (Task 1)", "mae"],
            "naive_mae_same_hours": comparison.loc["Naive: previous hour's volume", "mae"],
        })
        plot_actual_vs_predicted(test_windows)
        mlflow.log_artifact(str(LSTM_PATH), artifact_path="model")
        mlflow.log_artifact(str(OUTPUT_DIR / "01_lstm_training_curve.png"),
                            artifact_path="figures")
        mlflow.log_artifact(str(OUTPUT_DIR / "02_lstm_actual_vs_predicted.png"),
                            artifact_path="figures")
        logger.info("Logged LSTM run to MLflow experiment '%s'",
                    tracking.REGRESSION_EXPERIMENT)


# ---------- SHAP ----------

def run_shap(test_df, rf_model):
    """Explain the Task 1 random forest regressor (comparable model) with SHAP."""
    sample = test_df[data_prep.FEATURES].sample(SHAP_SAMPLE, random_state=RANDOM_STATE)
    logger.info("Computing SHAP values for %s test hours", SHAP_SAMPLE)
    explanation = shap.TreeExplainer(rf_model)(sample)

    importance = (pd.Series(np.abs(explanation.values).mean(axis=0),
                            index=data_prep.FEATURES)
                  .sort_values(ascending=False).round(1)
                  .rename_axis("feature").reset_index(name="mean_abs_shap"))
    path = OUTPUT_DIR / "shap_feature_importance.csv"
    importance.to_csv(path, index=False)
    logger.info("Saved SHAP importance to %s. Top 5: %s", path,
                ", ".join(importance["feature"].head(5)))

    shap.plots.beeswarm(explanation, max_display=TOP_FEATURES_SHOWN, show=False)
    plt.title("SHAP summary: random forest traffic volume model")
    save_figure(plt.gcf(), "03_shap_summary.png")

    shap.plots.bar(explanation, max_display=TOP_FEATURES_SHOWN, show=False)
    plt.title("Mean |SHAP value| (average impact on predicted volume)")
    save_figure(plt.gcf(), "04_shap_importance.png")

    # Local explanation: one weekday 16:00 hour in clear weather
    candidates = sample[(sample["hour"] == 16) & (sample["is_weekend"] == 0)
                        & (sample["weather_Clear"] == 1)]
    if candidates.empty:
        logger.warning("No weekday 16:00 clear-weather hour in the SHAP sample; "
                       "using the first sampled hour for the local explanation")
        position = 0
    else:
        position = sample.index.get_loc(candidates.index[0])
    logger.info("Local explanation for test hour %s",
                test_df.loc[sample.index[position], "date_time"])
    shap.plots.waterfall(explanation[position], max_display=TOP_FEATURES_SHOWN, show=False)
    plt.title("Why the model predicts this weekday 16:00 volume")
    save_figure(plt.gcf(), "05_shap_local_explanation.png")


def load_rf_model():
    try:
        model = joblib.load(RF_PATH)
    except FileNotFoundError:
        logger.error("Random forest not found at %s; run train_supervised.py first", RF_PATH)
        raise
    logger.info("Loaded random forest regressor from %s", RF_PATH)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Task 3 LSTM and SHAP.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        train_df, test_df = data_prep.prepare_data()
        rf_model = load_rf_model()
        tracking.setup_mlflow()
        run_lstm(train_df, test_df, rf_model)
        run_shap(test_df, rf_model)
    except Exception:
        logger.error("Task 3 could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()