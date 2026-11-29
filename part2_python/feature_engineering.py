"""Task 2: Feature engineering - create ML-ready features from the cleaned data.

This module only creates its own logger with getLogger(__name__).
Logging handlers are configured in the entry-point script (main.py).
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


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


def build_features(df):
    """Run all feature engineering steps, logging the shape before and after."""
    logger.info("Dataset shape before feature engineering: %d rows, %d columns", *df.shape)
    df = add_time_features(df)
    df = add_holiday_flag(df)
    logger.info("Dataset shape after feature engineering: %d rows, %d columns", *df.shape)
    return df