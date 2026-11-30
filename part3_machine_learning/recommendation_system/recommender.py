"""Task 5: travel-timing recommendation system for the I-94 corridor.

Combines the Task 1 models with historical data to recommend the quietest
travel window for a given day, weather and time range.
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow importing the shared Part 3 modules from the parent folder
PART3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3_DIR))
import data_prep  # noqa: E402

logger = logging.getLogger(__name__)

LOG_PATH = Path(__file__).resolve().parent / "recommender.log"
REGRESSOR_PATH = PART3_DIR / "models" / "random_forest_regressor.joblib"
CLASSIFIER_PATH = PART3_DIR / "models" / "random_forest_classifier.joblib"

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEATHER_CHOICES = ["Clear", "Clouds", "Rain", "Drizzle", "Snow", "Thunderstorm",
                   "Mist", "Fog", "Haze"]
PRECIPITATION = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
LOW_VISIBILITY = {"Fog", "Mist", "Haze", "Smoke"}
HIGH_RISK_THRESHOLD = 0.5    # classifier probability above which an hour is flagged
MIN_HOURS_FOR_PROFILE = 30   # fewer historical hours than this triggers a warning


class RecommenderError(Exception):
    """Invalid input that should stop the program with a clear message."""


def setup_logging(debug=False):
    """Log INFO+ to recommender.log (audit trail); only WARNING+ on the console."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG if debug else logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.DEBUG if debug else logging.WARNING)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    logging.captureWarnings(True)


def hour_of_day(value):
    hour = int(value)
    if not 0 <= hour <= 23:
        raise argparse.ArgumentTypeError(f"hour must be 0-23, got {value}")
    return hour


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return number


class LoggingArgumentParser(argparse.ArgumentParser):
    """Log invalid command-line input as an ERROR before exiting."""

    def error(self, message):
        logger.error("Invalid input: %s", message)
        super().error(message)


def build_parser():
    parser = LoggingArgumentParser(
        description="Recommend the quietest time to travel on the I-94 corridor.")
    parser.add_argument("--day", required=True, choices=DAYS, help="Day of the week.")
    parser.add_argument("--weather", default="Clear", choices=WEATHER_CHOICES,
                        help="Expected weather (default: Clear).")
    parser.add_argument("--holiday", action="store_true",
                        help="The journey is on a public holiday.")
    parser.add_argument("--start-hour", type=hour_of_day, default=6,
                        help="Earliest hour you could leave (default 6).")
    parser.add_argument("--end-hour", type=hour_of_day, default=21,
                        help="Latest hour you could leave (default 21).")
    parser.add_argument("--duration", type=positive_int, default=1,
                        help="Length of the travel window in hours (default 1).")
    parser.add_argument("--debug", action="store_true", help="Show DEBUG messages.")
    return parser


def load_models():
    try:
        regressor = joblib.load(REGRESSOR_PATH)
        classifier = joblib.load(CLASSIFIER_PATH)
    except FileNotFoundError:
        logger.error("Models not found in %s; run train_supervised.py first",
                     REGRESSOR_PATH.parent)
        raise
    logger.info("Loaded Task 1 random forest regressor and classifier")
    return regressor, classifier


def congestion_thresholds(df):
    """Quartile thresholds from Part 2, so predictions use the same categories."""
    return df["traffic_volume"].quantile([0.25, 0.5, 0.75]).to_numpy()


def congestion_level(volume, thresholds):
    q1, q2, q3 = thresholds
    if volume <= q1:
        return "Low"
    if volume <= q2:
        return "Medium"
    if volume <= q3:
        return "High"
    return "Severe"


def weather_profile(df, weather):
    """Typical temperature, cloud, rain and snow for the chosen weather, by month."""
    subset = df[df["weather_main"] == weather]
    if len(subset) < MIN_HOURS_FOR_PROFILE:
        logger.warning("Only %s historical hours of %s; weather profile is unreliable",
                       len(subset), weather)
    profile = (subset.groupby("month")[["temp_celsius", "clouds_all",
                                        "rain_1h_log", "snow_1h"]]
               .median().reindex(range(1, 13)))
    missing = profile["temp_celsius"].isna().sum()
    if missing:
        logger.info("%s never recorded in %s month(s); those months are skipped",
                    weather, missing)
    logger.debug("Weather profile for %s:\n%s", weather, profile)
    return profile.dropna()


def build_scenarios(args, profile):
    """One row per (hour, month) for the requested day and weather.

    Predictions are averaged over the months in which this weather occurs,
    so the recommendation reflects a typical day rather than one month.
    """
    day_index = DAYS.index(args.day)
    rows = []
    for hour in range(args.start_hour, args.end_hour + 1):
        for month, typical in profile.iterrows():
            row = {feature: 0 for feature in data_prep.FEATURES}
            row.update({
                "hour": hour, "day_of_week": day_index, "month": month,
                "is_weekend": int(day_index >= 5),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "dow_sin": np.sin(2 * np.pi * day_index / 7),
                "dow_cos": np.cos(2 * np.pi * day_index / 7),
                "is_holiday": int(args.holiday),
                f"weather_{args.weather}": 1,
                "is_precipitation": int(args.weather in PRECIPITATION),
                "is_low_visibility": int(args.weather in LOW_VISIBILITY),
                **typical.to_dict(),
            })
            rows.append(row)
    return pd.DataFrame(rows)[data_prep.FEATURES]


def predict_hours(scenarios, regressor, classifier, thresholds):
    """Average predicted volume and risk probability for each hour."""
    scenarios = scenarios.assign(
        volume=regressor.predict(scenarios),
        risk=classifier.predict_proba(scenarios)[:, 1],
    )
    by_hour = scenarios.groupby("hour")[["volume", "risk"]].mean().reset_index()
    by_hour["congestion"] = by_hour["volume"].apply(congestion_level,
                                                    thresholds=thresholds)
    return by_hour


def add_historical_average(by_hour, df, args):
    """Actual average volume for the same day of week and hour, for reference."""
    day_index = DAYS.index(args.day)
    history = (df[df["day_of_week"] == day_index]
               .groupby("hour")["traffic_volume"].mean())
    by_hour["historical_avg"] = by_hour["hour"].map(history)
    return by_hour


def best_windows(by_hour, duration, top=3):
    """Rank every window of `duration` consecutive hours by mean predicted volume."""
    windows = []
    for start in range(len(by_hour) - duration + 1):
        block = by_hour.iloc[start:start + duration]
        windows.append({
            "start": int(block["hour"].iloc[0]),
            "end": int(block["hour"].iloc[-1]) + 1,
            "volume": block["volume"].mean(),
            "max_risk": block["risk"].max(),
        })
    ranked = pd.DataFrame(windows).sort_values("volume")
    safe = ranked[ranked["max_risk"] < HIGH_RISK_THRESHOLD]
    if safe.empty:
        logger.warning("Every window is above the risk threshold; ranking by volume only")
        safe = ranked
    return safe.head(top)


def describe_conditions(args):
    day_names = {"Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday",
                 "Thu": "Thursday", "Fri": "Friday", "Sat": "Saturday",
                 "Sun": "Sunday"}
    weather = {"Clear": "clear weather", "Clouds": "cloudy weather",
               "Rain": "rain", "Drizzle": "drizzle", "Snow": "snow",
               "Thunderstorm": "a thunderstorm", "Mist": "mist", "Fog": "fog",
               "Haze": "haze"}[args.weather]
    holiday = " public-holiday" if args.holiday else ""
    return f"{day_names[args.day]}{holiday} journey in {weather}"


def hour_ranges(hours):
    """Collapse hours like [6, 7, 8, 15] into '06:00-09:00 and 15:00-16:00'."""
    ranges, start, previous = [], None, None
    for hour in hours:
        if start is None:
            start = previous = hour
        elif hour == previous + 1:
            previous = hour
        else:
            ranges.append((start, previous + 1))
            start = previous = hour
    if start is not None:
        ranges.append((start, previous + 1))
    return " and ".join(f"{a:02d}:00-{b:02d}:00" for a, b in ranges)


def plain_language(args, windows, by_hour):
    best = windows.iloc[0]
    start, end = int(best["start"]), int(best["end"])
    busiest = by_hour.loc[by_hour["volume"].idxmax()]
    text = (f"For a {describe_conditions(args)}, consider travelling between "
            f"{start:02d}:00 and {end:02d}:00, when traffic is "
            f"predicted to be about {best['volume']:,.0f} vehicles per hour. "
            f"The busiest hour in your range is {int(busiest['hour']):02d}:00 "
            f"(about {busiest['volume']:,.0f} vehicles per hour).")
    risky = by_hour[by_hour["risk"] >= HIGH_RISK_THRESHOLD]["hour"]
    if not risky.empty:
        text += (f" Avoid {hour_ranges(risky.astype(int).tolist())} if you can: "
                 f"the model flags these hours as high-risk "
                 f"(heavy traffic in poor weather).")
    return text


def print_report(args, by_hour, windows):
    """Output for the user (print is allowed for CLI answers)."""
    print(f"\nTravel-timing recommendation: {describe_conditions(args)}")
    print(f"Leaving between {args.start_hour:02d}:00 and {args.end_hour:02d}:00, "
          f"{args.duration}-hour window\n")
    table = by_hour.assign(
        hour=by_hour["hour"].map("{:02d}:00".format),
        volume=by_hour["volume"].round(0).astype(int),
        historical_avg=by_hour["historical_avg"].round(0).astype(int),
        risk=(100 * by_hour["risk"]).round(0).astype(int).astype(str) + "%",
    ).rename(columns={"hour": "Hour", "volume": "Predicted volume",
                      "congestion": "Congestion", "risk": "High-risk prob.",
                      "historical_avg": "Historical avg (all weather)"})
    print(table[["Hour", "Predicted volume", "Congestion", "High-risk prob.",
                 "Historical avg (all weather)"]].to_string(index=False))
    print("\nBest windows:")
    for rank, row in enumerate(windows.itertuples(), start=1):
        print(f"  {rank}. {row.start:02d}:00-{row.end:02d}:00  "
              f"~{row.volume:,.0f} vehicles/hour")
    print(f"\n{plain_language(args, windows, by_hour)}")
    print("\nNote: 'high-risk' is a proxy (heavy traffic + severe or low-visibility "
          "weather), not a prediction of actual accidents.\n")


def main():
    debug = "--debug" in sys.argv
    setup_logging(debug)
    args = build_parser().parse_args()
    logger.info("Recommendation requested: %s", vars(args))
    try:
        if args.start_hour > args.end_hour:
            raise RecommenderError("--start-hour must not be after --end-hour")
        if args.end_hour - args.start_hour + 1 < args.duration:
            raise RecommenderError("--duration is longer than the time range")

        df = data_prep.load_featured_data()
        df = data_prep.add_model_columns(df)
        regressor, classifier = load_models()
        profile = weather_profile(df, args.weather)
        scenarios = build_scenarios(args, profile)
        by_hour = predict_hours(scenarios, regressor, classifier,
                                congestion_thresholds(df))
        by_hour = add_historical_average(by_hour, df, args)
        windows = best_windows(by_hour, args.duration)
        best = windows.iloc[0]
        logger.info("Recommended %02d:00-%02d:00 (~%.0f vehicles/hour)",
                    best["start"], best["end"], best["volume"])
        print_report(args, by_hour, windows)
    except RecommenderError as error:
        logger.error("Invalid input: %s", error)
        sys.exit(2)
    except Exception:
        logger.error("Recommendation could not be produced; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()