"""Prepare the Part 3 modelling data: proxy label, feature set and chronological split."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURED_DATA_PATH = PROJECT_ROOT / "part2_python" / "output" / "featured_traffic.csv"

# Proxy accident-risk label (see README: this is NOT a real accident label)
SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
HIGH_CONGESTION = ["High", "Severe"]

CLASS_TARGET = "high_risk"
REG_TARGET = "traffic_volume"

# Common feature set shared by the classification and regression models
TIME_FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_holiday",
]
WEATHER_FEATURES = [
    "weather_Clear", "weather_Clouds", "weather_Drizzle", "weather_Fog",
    "weather_Haze", "weather_Mist", "weather_Rain", "weather_Smoke",
    "weather_Snow", "weather_Squall", "weather_Thunderstorm",
    "is_precipitation", "is_low_visibility",
    "temp_celsius", "clouds_all", "rain_1h_log", "snow_1h",
]
FEATURES = TIME_FEATURES + WEATHER_FEATURES

TEST_SIZE = 0.2
MAX_CLASS_RATE_GAP = 2.0  # percentage points between train and test before warning


def load_featured_data(path=FEATURED_DATA_PATH):
    """Load the Part 2 featured dataset."""
    try:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""],
                         parse_dates=["date_time"])
    except FileNotFoundError:
        logger.error("Featured data not found at %s; run Part 2 main.py first", path)
        raise
    logger.info("Loaded featured data from %s: %s rows, %s columns",
                path, df.shape[0], df.shape[1])
    return df


def add_proxy_label(df):
    """Add the proxy accident-risk label defined in the capstone brief."""
    high_congestion = df["congestion_category"].isin(HIGH_CONGESTION)
    risky_weather = (
        df["weather_main"].isin(SEVERE_WEATHER)
        | (df["is_low_visibility"] == 1)
    )
    df[CLASS_TARGET] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy label created: %s high-risk hours (%.1f%%)",
                df[CLASS_TARGET].sum(), 100 * df[CLASS_TARGET].mean())
    return df


def add_model_columns(df):
    """Add model-ready columns that need no fitting (so no leakage)."""
    df["rain_1h_log"] = np.log1p(df["rain_1h"])
    return df


def chronological_split(df, test_size=TEST_SIZE):
    """Split by time: earliest hours for training, latest hours for testing."""
    df = df.sort_values("date_time").reset_index(drop=True)
    split_index = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    for name, part in [("Train", train_df), ("Test", test_df)]:
        logger.info("%s set: %s rows, %s to %s, high-risk %.2f%%",
                    name, len(part), part["date_time"].min(),
                    part["date_time"].max(), 100 * part[CLASS_TARGET].mean())

    gap = 100 * abs(train_df[CLASS_TARGET].mean() - test_df[CLASS_TARGET].mean())
    if gap > MAX_CLASS_RATE_GAP:
        logger.warning("High-risk rate differs by %.2f percentage points "
                       "between train and test", gap)
    return train_df, test_df


def prepare_data():
    """Run all preparation steps and return the train and test sets."""
    df = load_featured_data()
    df = add_proxy_label(df)
    df = add_model_columns(df)
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        logger.error("Missing feature columns: %s", missing)
        raise ValueError(f"Missing feature columns: {missing}")
    logger.info("Feature set: %s features", len(FEATURES))
    return chronological_split(df)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    prepare_data()