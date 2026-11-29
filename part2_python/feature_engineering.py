"""Task 2: Feature engineering - create ML-ready features from the cleaned data.

This module only creates its own logger with getLogger(__name__).
Logging handlers are configured in the entry-point script (main.py).
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Weather conditions grouped into derived indicators.
PRECIPITATION_WEATHER = ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]

# Continuous variables to standardise with a z-score.
SCALE_COLUMNS = ["temp", "clouds_all"]

# Highly skewed variables: log-transformed with log(1 + x) before the
# z-score. rain_1h is 0 mm in about 95% of hours, so a plain z-score would
# produce extreme values (max ~72); the log transform reduces this (~20).
LOG_SCALE_COLUMNS = ["rain_1h"]

# Congestion categories, from lowest to highest traffic quartile.
CONGESTION_LABELS = ["Low", "Medium", "High", "Severe"]

def add_time_features(df):
    """Add hour, day of week, month, weekend flag and cyclical encodings.

    Cyclical encoding maps hour (0-23) and day of week (0-6) onto a circle
    using sine and cosine, so that e.g. 23:00 and 00:00 (or Sunday and
    Monday) are treated as neighbours rather than far apart.
    """
    df = df.copy()
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek      # 0 = Monday, 6 = Sunday
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    logger.info("Added time features: hour, day_of_week, month, is_weekend, "
                "hour_sin/cos, dow_sin/cos")
    logger.debug("Weekend hours: %d of %d (%.1f%%)",
                 df["is_weekend"].sum(), len(df), 100 * df["is_weekend"].mean())
    return df


def add_holiday_flag(df):
    """Add is_holiday = 1 for every hour of a holiday date.

    In the raw data the holiday name appears only on the 00:00 record of
    each holiday (all other hours say "None"), as found in Part 1. The flag
    is therefore based on the holiday dates, not the label itself, so that
    all hours of a holiday are flagged rather than only midnight.
    """
    df = df.copy()
    dates = df["date_time"].dt.normalize()
    holiday_dates = dates[df["holiday"] != "None"].unique()
    df["is_holiday"] = dates.isin(holiday_dates).astype(int)

    n_labelled = int((df["holiday"] != "None").sum())
    logger.info("Added is_holiday: %d hours flagged across %d holiday dates "
                "(raw label marked only %d hours)",
                df["is_holiday"].sum(), len(holiday_dates), n_labelled)
    logger.debug("Holidays found: %s",
                 sorted(df.loc[df["holiday"] != "None", "holiday"].unique()))
    return df


def add_weather_features(df):
    """Encode weather_main and add derived weather indicators.

    - One-hot encoding of weather_main: one 0/1 column per condition
      (e.g. weather_Rain), so models do not assume an order between
      categories. The original weather_main column is kept for reference.
    - is_precipitation: 1 if rain, drizzle, snow, thunderstorm or squall.
    - is_low_visibility: 1 if fog, mist, haze or smoke (used by the Part 3
      accident-risk proxy label).
    - temp_celsius: temperature converted from Kelvin.
    """
    df = df.copy()

    weather_dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, weather_dummies], axis=1)
    logger.info("One-hot encoded weather_main into %d columns", weather_dummies.shape[1])
    logger.debug("Weather columns created: %s", list(weather_dummies.columns))

    df["is_precipitation"] = df["weather_main"].isin(PRECIPITATION_WEATHER).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    logger.info("Added weather indicators: is_precipitation (%d hours), is_low_visibility (%d hours)",
                df["is_precipitation"].sum(), df["is_low_visibility"].sum())

    df["temp_celsius"] = df["temp"] - 273.15
    logger.info("Added temp_celsius (Kelvin - 273.15)")
    return df


def _zscore(values):
    """Return z-scores (mean 0, standard deviation 1), plus the mean and std."""
    mean = np.mean(values)
    std = np.std(values)
    return (values - mean) / std, mean, std


def add_scaled_features(df, columns=SCALE_COLUMNS, log_columns=LOG_SCALE_COLUMNS):
    """Add z-score standardised versions of continuous variables (NumPy).

    z = (value - mean) / standard deviation, giving a mean of 0 and a
    standard deviation of 1, so variables in different units are comparable.
    Highly skewed variables are first log-transformed with log(1 + x),
    which compresses large values and handles zeros (log(1 + 0) = 0).

    Note: the statistics are computed on the full dataset here. In Part 3
    they should be fitted on the training set only, to avoid leakage.
    """
    df = df.copy()
    created = []

    for column in columns:
        values = df[column].to_numpy(dtype=float)
        if np.std(values) == 0:
            logger.warning("%s has zero variance; scaled column not created", column)
            continue
        df[f"{column}_scaled"], mean, std = _zscore(values)
        created.append(f"{column}_scaled")
        logger.debug("%s: mean = %.4f, standard deviation = %.4f", column, mean, std)

    for column in log_columns:
        values = np.log1p(df[column].to_numpy(dtype=float))
        if np.std(values) == 0:
            logger.warning("%s has zero variance after log transform; scaled column not created",
                           column)
            continue
        df[f"{column}_log_scaled"], mean, std = _zscore(values)
        created.append(f"{column}_log_scaled")
        logger.debug("%s: log1p mean = %.4f, standard deviation = %.4f; skewness %.1f -> %.1f",
                     column, mean, std, df[column].skew(), df[f"{column}_log_scaled"].skew())

    logger.info("Added z-score scaled features: %s", created)
    return df


def add_congestion_category(df, labels=CONGESTION_LABELS):
    """Add a data-driven congestion category based on traffic_volume quartiles.

    Logic (matching the Part 3 brief):
        traffic_volume <= Q1        -> Low
        Q1 < traffic_volume <= Q2   -> Medium
        Q2 < traffic_volume <= Q3   -> High
        traffic_volume > Q3         -> Severe
    The thresholds come from the data itself, so each category holds about
    25% of hours. Thresholds are logged at DEBUG as intermediate values.
    """
    df = df.copy()
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.50, 0.75]).to_numpy()
    logger.debug("Congestion quartile thresholds: Q1 = %.1f, Q2 = %.1f, Q3 = %.1f", q1, q2, q3)

    bins = [-np.inf, q1, q2, q3, np.inf]
    df["congestion_category"] = pd.cut(df["traffic_volume"], bins=bins, labels=labels)

    counts = df["congestion_category"].value_counts().reindex(labels)
    logger.info("Added congestion_category (quartile-based): %s", counts.to_dict())
    return df


def build_features(df):
    """Run all feature engineering steps, logging the shape before and after."""
    logger.info("Dataset shape before feature engineering: %d rows, %d columns", *df.shape)
    df = add_time_features(df)
    df = add_holiday_flag(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_category(df)
    logger.info("Dataset shape after feature engineering: %d rows, %d columns", *df.shape)
    return df