"""Tasks 6.4 and 6.5: simulated model monitoring with PASS / ALERT status.

The test period (Oct 2017 - Sep 2018) is replayed month by month as if it were
live data arriving after deployment. Each month is checked for:
  * prediction error drift: the champion regressor's monthly MAE compared with
    its MAE at deployment (recorded in MLflow), and
  * feature distribution drift: two-sample Kolmogorov-Smirnov tests comparing
    the month's weather features with the same calendar month in training.

Run from the part3_machine_learning folder:
    python -m monitoring.monitor
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error

import data_prep
import tracking

logger = logging.getLogger(__name__)

MONITORING_DIR = Path(__file__).resolve().parent
LOG_PATH = MONITORING_DIR / "monitoring.log"
REPORT_PATH = MONITORING_DIR / "monitoring_report.csv"
DASHBOARD_PATH = MONITORING_DIR / "monitoring_dashboard.png"

MODEL_NAME = "traffic_volume_regressor"
ALIAS = "champion"
# snow_1h is excluded: the gauge records 0 mm in almost every snow hour
DRIFT_FEATURES = ["temp_celsius", "clouds_all", "rain_1h_log"]

# Alert rules
MAX_ERROR_RATIO = 1.25   # ALERT if monthly MAE > 125% of MAE at deployment
KS_P_VALUE = 0.05        # drift must be statistically significant ...
KS_MIN_STATISTIC = 0.20  # ... and large enough to matter (KS distance D)
MIN_HOURS = 300          # months with fewer hours are not assessed


def setup_logging(debug=False):
    """Send log records to the console and to monitoring.log."""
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
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.captureWarnings(True)


def load_champion():
    """Load the deployed model and the MAE it had when it was approved."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    baseline_mae = client.get_run(version.run_id).data.metrics["mae"]
    logger.info("Monitoring %s v%s; MAE at deployment = %.1f",
                MODEL_NAME, version.version, baseline_mae)
    return model, baseline_mae


def check_month(month, live, reference, model, baseline_mae):
    """Run the error and feature drift checks for one month."""
    predictions = model.predict(live[data_prep.FEATURES])
    mae = mean_absolute_error(live["traffic_volume"], predictions)
    row = {"month": str(month), "hours": len(live), "mae": round(mae, 1),
           "error_ratio": round(mae / baseline_mae, 2)}
    reasons = []
    if row["error_ratio"] > MAX_ERROR_RATIO:
        reasons.append(f"MAE {mae:.0f} is {row['error_ratio']:.2f}x deployment MAE")

    for feature in DRIFT_FEATURES:
        test = ks_2samp(reference[feature], live[feature])
        row[f"ks_{feature}"] = round(test.statistic, 3)
        row[f"p_{feature}"] = round(test.pvalue, 4)
        if test.pvalue < KS_P_VALUE and test.statistic >= KS_MIN_STATISTIC:
            reasons.append(f"{feature} drift (KS D={test.statistic:.2f}, "
                           f"p={test.pvalue:.3g})")

    row["status"] = "ALERT" if reasons else "PASS"
    row["reasons"] = "; ".join(reasons)
    if reasons:
        logger.warning("%s ALERT - requires investigation: %s", month, row["reasons"])
    else:
        logger.info("%s PASS - MAE %.0f (%.2fx deployment), no material drift",
                    month, mae, row["error_ratio"])
    return row


def run_monitoring(train_df, test_df, model, baseline_mae):
    test_df = test_df.assign(period=test_df["date_time"].dt.to_period("M"))
    rows = []
    for month, live in test_df.groupby("period"):
        if len(live) < MIN_HOURS:
            logger.info("%s skipped: only %s hours of data", month, len(live))
            continue
        reference = train_df[train_df["month"] == month.month]
        rows.append(check_month(month, live, reference, model, baseline_mae))
    return pd.DataFrame(rows)


def plot_dashboard(report, baseline_mae):
    """Two panels: monthly error vs threshold, and feature drift by month."""
    colours = np.where(report["status"] == "ALERT", "#d62728", "#2ca02c")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax1.bar(report["month"], report["mae"], color=colours)
    ax1.axhline(baseline_mae, color="grey", linestyle="--",
                label=f"MAE at deployment ({baseline_mae:.0f})")
    ax1.axhline(baseline_mae * MAX_ERROR_RATIO, color="#d62728", linestyle=":",
                label=f"Alert threshold ({MAX_ERROR_RATIO:.0%} of deployment MAE)")
    ax1.set(title="Prediction error drift: monthly MAE (red = ALERT month)",
            ylabel="MAE (vehicles per hour)")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

    for feature in DRIFT_FEATURES:
        ax2.plot(report["month"], report[f"ks_{feature}"], marker="o", label=feature)
    ax2.axhline(KS_MIN_STATISTIC, color="#d62728", linestyle=":",
                label=f"Alert threshold (KS D = {KS_MIN_STATISTIC})")
    ax2.set(title="Feature distribution drift vs same calendar month in training",
            ylabel="KS statistic (D)", xlabel="Month")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    for label in ax2.get_xticklabels():
        label.set_rotation(45)

    overall = "ALERT" if (report["status"] == "ALERT").any() else "PASS"
    fig.suptitle(f"Model monitoring dashboard - {MODEL_NAME} ({ALIAS}): "
                 f"{(report['status'] == 'ALERT').sum()} of {len(report)} months ALERT",
                 fontweight="bold", color="#d62728" if overall == "ALERT" else "#2ca02c")
    fig.tight_layout()
    try:
        fig.savefig(DASHBOARD_PATH, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save dashboard to %s", DASHBOARD_PATH, exc_info=True)
        raise
    finally:
        plt.close(fig)
    logger.info("Saved monitoring dashboard to %s", DASHBOARD_PATH)


def parse_args():
    parser = argparse.ArgumentParser(description="Tasks 6.4-6.5 model monitoring.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        tracking.setup_mlflow()
        model, baseline_mae = load_champion()
        train_df, test_df = data_prep.prepare_data()
        report = run_monitoring(train_df, test_df, model, baseline_mae)
        report.to_csv(REPORT_PATH, index=False)
        logger.info("Saved monitoring report to %s", REPORT_PATH)
        plot_dashboard(report, baseline_mae)

        latest = report.iloc[-1]
        alerts = (report["status"] == "ALERT").sum()
        logger.info("Summary: %s of %s months ALERT; latest month %s is %s",
                    alerts, len(report), latest["month"], latest["status"])
        if latest["status"] == "ALERT":
            logger.warning("SYSTEM STATUS: ALERT / Requires investigation (%s)",
                           latest["reasons"])
        else:
            logger.info("SYSTEM STATUS: PASS / Normal")
    except Exception:
        logger.error("Monitoring could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()