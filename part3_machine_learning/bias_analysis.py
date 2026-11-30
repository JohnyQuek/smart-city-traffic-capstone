"""Task 7: bias and fairness analysis - data coverage and error by condition.

Scores the Task 1 random forest models on the test period and breaks their
errors down by day type, weather, time of day and season, to show where
errors are distributed unevenly. Also summarises data coverage by year.
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, precision_score, recall_score

import data_prep

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PART3_DIR / "outputs" / "task7_bias"
LOG_PATH = PART3_DIR / "bias_analysis.log"
REGRESSOR_PATH = PART3_DIR / "models" / "random_forest_regressor.joblib"
CLASSIFIER_PATH = PART3_DIR / "models" / "random_forest_classifier.joblib"

WEATHER_GROUPS = {
    "Thunderstorm": "Severe", "Squall": "Severe", "Snow": "Severe",
    "Fog": "Low visibility", "Mist": "Low visibility",
    "Haze": "Low visibility", "Smoke": "Low visibility",
    "Rain": "Rain/drizzle", "Drizzle": "Rain/drizzle",
    "Clouds": "Cloudy", "Clear": "Clear",
}
TIME_BINS = [-1, 5, 9, 14, 18, 23]
TIME_LABELS = ["Night 00-05", "AM peak 06-09", "Midday 10-14",
               "PM peak 15-18", "Evening 19-23"]
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
           5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
           9: "Autumn", 10: "Autumn", 11: "Autumn"}
GROUPINGS = {"day_type": "Day type", "weather_group": "Weather",
             "time_band": "Time of day", "season": "Season"}
MAE_GAP_WARNING = 1.5  # warn if a group's MAE is 1.5x the overall MAE


def setup_logging(debug=False):
    """Send log records to the console and to bias_analysis.log."""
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


def coverage_by_year(df):
    """Hours recorded per year compared with the hours in that period."""
    rows = []
    for year, group in df.groupby(df["date_time"].dt.year):
        start = max(pd.Timestamp(f"{year}-01-01"), df["date_time"].min().floor("D"))
        end = min(pd.Timestamp(f"{year}-12-31 23:00"), df["date_time"].max())
        possible = int((end - start) / pd.Timedelta(hours=1)) + 1
        rows.append({"year": year, "hours_recorded": len(group),
                     "hours_possible": possible,
                     "coverage_pct": round(100 * len(group) / possible, 1)})
    coverage = pd.DataFrame(rows)
    total = coverage["hours_recorded"].sum() / coverage["hours_possible"].sum()
    logger.info("Overall coverage: %.1f%% of hours between first and last record",
                100 * total)
    for row in coverage.itertuples():
        if row.coverage_pct < 75:
            logger.warning("Low coverage in %s: %.1f%% of hours recorded",
                           row.year, row.coverage_pct)
    return coverage


def add_groups(test_df, regressor, classifier):
    """Add predictions and the grouping columns used in the breakdown."""
    features = test_df[data_prep.FEATURES]
    test_df = test_df.assign(predicted_volume=regressor.predict(features),
                             predicted_risk=classifier.predict(features))
    day_type = pd.Series("Weekday", index=test_df.index)
    day_type[test_df["is_weekend"] == 1] = "Weekend"
    day_type[test_df["is_holiday"] == 1] = "Holiday"
    return test_df.assign(
        day_type=day_type,
        weather_group=test_df["weather_main"].map(WEATHER_GROUPS),
        time_band=pd.cut(test_df["hour"], bins=TIME_BINS, labels=TIME_LABELS),
        season=test_df["month"].map(SEASONS),
    )


def error_by_group(df, column, overall_mae):
    """Regression and classification errors for each value of one grouping."""
    rows = []
    for value, group in df.groupby(column, observed=True):
        y, pred = group[data_prep.CLASS_TARGET], group["predicted_risk"]
        positives, flagged = int(y.sum()), int(pred.sum())
        mae = mean_absolute_error(group["traffic_volume"], group["predicted_volume"])
        rows.append({
            "grouping": GROUPINGS[column], "group": value, "hours": len(group),
            "mean_volume": round(group["traffic_volume"].mean()),
            "mae": round(mae), "mae_vs_overall": round(mae / overall_mae, 2),
            "high_risk_hours": positives,
            "recall": round(recall_score(y, pred), 3) if positives else np.nan,
            "precision": round(precision_score(y, pred), 3) if flagged else np.nan,
            "false_alarms": int(((pred == 1) & (y == 0)).sum()),
        })
        if mae > MAE_GAP_WARNING * overall_mae:
            logger.warning("%s = %s: MAE %.0f is %.1fx the overall MAE",
                           GROUPINGS[column], value, mae, mae / overall_mae)
    return rows


def plot_mae_by_group(table, overall_mae):
    """One panel per grouping: MAE by group against the overall MAE."""
    fig, axes = plt.subplots(1, len(GROUPINGS), figsize=(16, 4), sharey=True)
    for ax, (column, title) in zip(axes, GROUPINGS.items()):
        part = table[table["grouping"] == title]
        colours = np.where(part["mae_vs_overall"] > MAE_GAP_WARNING, "#d62728", "#1f77b4")
        ax.bar(part["group"].astype(str), part["mae"], color=colours)
        ax.axhline(overall_mae, color="grey", linestyle="--")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("MAE (vehicles per hour)")
    fig.suptitle(f"Random forest error by condition, test period "
                 f"(dashed = overall MAE {overall_mae:.0f}; red = more than "
                 f"{MAE_GAP_WARNING}x overall)")
    fig.tight_layout()
    path = OUTPUT_DIR / "error_by_condition.png"
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save figure to %s", path, exc_info=True)
        raise
    finally:
        plt.close(fig)
    logger.info("Saved figure to %s", path)


def save_table(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    logger.info("Saved table to %s", path)


def parse_args():
    parser = argparse.ArgumentParser(description="Task 7 bias and fairness analysis.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df = data_prep.add_model_columns(
            data_prep.add_proxy_label(data_prep.load_featured_data()))
        save_table(coverage_by_year(df), "coverage_by_year.csv")

        train_df, test_df = data_prep.prepare_data()
        regressor = joblib.load(REGRESSOR_PATH)
        classifier = joblib.load(CLASSIFIER_PATH)
        test_df = add_groups(test_df, regressor, classifier)
        overall_mae = mean_absolute_error(test_df["traffic_volume"],
                                          test_df["predicted_volume"])
        logger.info("Overall test MAE: %.1f", overall_mae)

        rows = []
        for column in GROUPINGS:
            rows += error_by_group(test_df, column, overall_mae)
        table = pd.DataFrame(rows)
        logger.info("Error by condition:\n%s", table.to_string(index=False))
        save_table(table, "error_by_condition.csv")
        plot_mae_by_group(table, overall_mae)
    except Exception:
        logger.error("Bias analysis could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()