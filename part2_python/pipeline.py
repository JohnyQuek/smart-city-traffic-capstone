"""Task 1: Data pipeline - load, validate and clean the raw traffic data.

This module only creates its own logger with getLogger(__name__).
Logging handlers are configured in the entry-point script (main.py).
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Location of the raw dataset, worked out relative to this file
# (part2_python/ -> project root -> data/raw/), so the pipeline runs
# correctly regardless of which folder it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"

# Columns the raw dataset must contain before any processing can start.
EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]

# How each categorical column is standardised, following its dominant
# convention in the raw data: (rule, reason used in the log message).
CATEGORICAL_RULES = {
    "holiday": ("strip", "surrounding whitespace removed"),
    "weather_main": ("title", "inconsistent case/whitespace standardised to Title Case"),
    "weather_description": ("lower", "inconsistent case/whitespace standardised to lower case"),
}

# Expected format of the date_time column, e.g. "2012-10-02 09:00:00".
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def load_raw_data(path=RAW_DATA_PATH):
    """Load the raw traffic CSV file into a DataFrame.
    
    Logs an INFO message with the number of rows and columns on success.
    On failure, logs an ERROR describing the problem and re-raises the
    exception so that the entry point can stop the pipeline gracefully.
    """

    path = Path(path)
    try:
        # keep_default_na=False stops pandas treating the text "None" in the
        # holiday column (meaning "not a holiday") as a missing value;
        # only genuinely empty cells are treated as missing.
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except FileNotFoundError:
        logger.error("Raw data file not found at %s.", path)
        raise
    except pd.errors.EmptyDataError:
        logger.error("Raw data file at %s is empty.", path)
        raise
    except pd.errors.ParserError:
        logger.error("Raw data file at %s could not be parsed as CSV.", path)
        raise

    n_rows, n_cols = df.shape
    logger.info("Loaded raw data from %s with %d rows and %d columns.", path, n_rows, n_cols)
    return df


def validate_schema(df, expected_columns=EXPECTED_COLUMNS):
    """Check that all expected columns are present before any processing.

    - Missing columns: logs an ERROR and raises ValueError, because later
      cleaning steps depend on them and the pipeline cannot continue.
    - Extra columns: logs a WARNING; the pipeline can continue because
      the extra columns are simply not used.
    """
    actual_columns = set(df.columns)
    expected_set = set(expected_columns)

    missing = [col for col in expected_columns if col not in actual_columns]
    extra = [col for col in df.columns if col not in expected_set]

    if missing:
        logger.error("Schema validation failed: %d expected column(s) missing: %s",
                     len(missing), missing)
        raise ValueError(f"Missing expected columns: {missing}")

    if extra:
        logger.warning("Schema validation: %d unexpected column(s) found and will be ignored: %s",
                       len(extra), extra)

    logger.info("Schema validation passed: all %d expected columns present",
                len(expected_columns))
    return df


def standardise_categoricals(df, rules=CATEGORICAL_RULES):
    """Standardise inconsistent text values in the categorical columns.

    Loops over each categorical column, applies its rule, and logs the
    result separately per column: a WARNING with the number of values
    changed and the reason, or an INFO message if nothing changed.
    """
    df = df.copy()
    for column, (rule, reason) in rules.items():
        original = df[column]
        cleaned = original.str.strip()
        if rule == "lower":
            cleaned = cleaned.str.lower()
        elif rule == "title":
            cleaned = cleaned.str.title()

        # fillna("") makes the comparison safe if any values are missing
        n_changed = int((cleaned.fillna("") != original.fillna("")).sum())
        df[column] = cleaned

        if n_changed > 0:
            logger.warning("Standardised %d value(s) in '%s' (%s)", n_changed, column, reason)
        else:
            logger.info("'%s': no inconsistent values found", column)

        logger.debug("'%s' now has %d distinct values: %s",
                     column, cleaned.nunique(), sorted(cleaned.dropna().unique()))
    return df


def parse_datetime(df, column="date_time", fmt=DATETIME_FORMAT):
    """Parse and validate the date/time column.

    1. Convert text to datetime using an explicit format; values that do
       not match become NaT. If none can be parsed: ERROR + ValueError.
       If only some fail: WARNING and those rows are dropped.
    2. Check timestamps fall exactly on the hour (flag only; rows kept).
    3. Check chronological order; sort the rows if needed.
    4. Log the resulting date range.
    """
    df = df.copy()
    n_total = len(df)
    df[column] = pd.to_datetime(df[column], format=fmt, errors="coerce")

    # 1. Unparseable values
    n_invalid = int(df[column].isna().sum())
    if n_invalid == n_total:
        logger.error("Could not parse any '%s' values with format %s", column, fmt)
        raise ValueError(f"No valid values in '{column}' for format {fmt}")
    if n_invalid > 0:
        df = df.dropna(subset=[column]).reset_index(drop=True)
        logger.warning("Dropped %d row(s) with unparseable '%s' values (not in format %s)",
                       n_invalid, column, fmt)
    else:
        logger.info("Parsed '%s': all %d values valid (format %s)", column, n_total, fmt)

    # 2. Timestamps on the hour
    off_hour = (df[column].dt.minute != 0) | (df[column].dt.second != 0)
    n_off_hour = int(off_hour.sum())
    if n_off_hour > 0:
        logger.warning("%d timestamp(s) do not fall exactly on the hour (rows kept)", n_off_hour)
    else:
        logger.info("All timestamps fall exactly on the hour")

    # 3. Chronological order
    if df[column].is_monotonic_increasing:
        logger.info("Records are in chronological order")
    else:
        df = df.sort_values(column, kind="stable").reset_index(drop=True)
        logger.warning("Records were not in chronological order; %d rows sorted by '%s'",
                       len(df), column)

    # 4. Date range
    logger.info("Date range: %s to %s", df[column].min(), df[column].max())
    logger.debug("Distinct days covered: %d", df[column].dt.normalize().nunique())
    return df