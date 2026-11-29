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
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_traffic.csv"
FEATURED_DATA_PATH = OUTPUT_DIR / "featured_traffic.csv"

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

# Weather conditions ranked from most to least severe. When one hour has
# several weather records, the most severe condition is kept, as it best
# reflects driving conditions in that hour (and matters for Part 3's
# accident-risk proxy).
WEATHER_SEVERITY = [
    "Thunderstorm", "Squall", "Snow", "Rain", "Drizzle",
    "Fog", "Mist", "Haze", "Smoke", "Clouds", "Clear",
]

# Plausible value ranges for numeric columns: (minimum, maximum, reason).
# None means no limit on that side. Values outside the range are treated as
# sensor errors and imputed with the median for the same calendar month.
OUTLIER_RULES = {
    "temp": (220, 320, "outside plausible range for Minnesota"),            # Kelvin; catches 0 K
    "rain_1h": (0, 9000, "outside physically plausible range"),             # mm per hour
    "snow_1h": (0, None, "negative snowfall is impossible"),
    "clouds_all": (0, 100, "cloud cover must be 0-100%"),
    "traffic_volume": (0, None, "negative traffic counts are impossible"),
}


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


def remove_duplicates(df, severity=WEATHER_SEVERITY):
    """Remove exact duplicates, then merge records sharing a timestamp.

    1. Exact duplicate rows (identical in every column) are removed.
    2. Hours recorded more than once (one row per weather condition) are
       merged into a single row per hour:
       - the record with the most severe weather_main is kept;
       - temp is averaged across that hour's records;
       - n_weather_conditions records how many conditions were reported.
    """
    df = df.copy()

    # 1. Exact duplicate rows
    n_exact = int(df.duplicated().sum())
    if n_exact > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.warning("Removed %d exact duplicate row(s) (identical in every column)", n_exact)
    else:
        logger.info("No exact duplicate rows found")

    # 2. Hours with more than one record
    rows_per_hour = df.groupby("date_time")["date_time"].transform("size")
    n_multi_hours = int(df.loc[rows_per_hour > 1, "date_time"].nunique())
    if n_multi_hours == 0:
        logger.info("Each timestamp appears once; no hourly merging needed")
        df["n_weather_conditions"] = 1
        return df

    # Traffic should be identical within an hour; flag it if not
    n_traffic_conflicts = int((df.groupby("date_time")["traffic_volume"].nunique() > 1).sum())
    if n_traffic_conflicts > 0:
        logger.warning("%d hour(s) have conflicting traffic_volume values; "
                       "the most severe weather record's value is kept", n_traffic_conflicts)
    else:
        logger.info("traffic_volume is consistent across records sharing a timestamp")

    # Rank each record's weather severity (0 = most severe)
    rank = {condition: i for i, condition in enumerate(severity)}
    df["_severity"] = df["weather_main"].map(rank)
    unknown = sorted(df.loc[df["_severity"].isna(), "weather_main"].unique())
    if unknown:
        logger.warning("Weather condition(s) not in severity ranking, treated as least severe: %s",
                       unknown)
    df["_severity"] = df["_severity"].fillna(len(severity))

    # Hour-level values computed before merging
    n_temp_conflicts = int((df.groupby("date_time")["temp"].nunique() > 1).sum())
    hourly_temp = df.groupby("date_time")["temp"].mean()
    n_conditions = df.groupby("date_time").size()

    # Keep the most severe record per hour
    n_before = len(df)
    df = (df.sort_values(["date_time", "_severity"], kind="stable")
            .drop_duplicates(subset="date_time", keep="first")
            .drop(columns="_severity")
            .reset_index(drop=True))
    df["temp"] = df["date_time"].map(hourly_temp)
    df["n_weather_conditions"] = df["date_time"].map(n_conditions)

    logger.warning("Merged %d row(s) sharing a timestamp into %d hour(s): "
                   "one row per hour, most severe weather kept",
                   n_before - len(df), n_multi_hours)
    logger.info("Temperature averaged within %d hour(s) where duplicate records differed",
                n_temp_conflicts)
    logger.debug("Weather severity ranking (most to least severe): %s", severity)
    logger.info("After duplicate handling: %d rows (one per hour)", len(df))
    return df


def handle_outliers(df, rules=OUTLIER_RULES):
    """Detect impossible values and impute them with the monthly median.

    Loops over each numeric column in OUTLIER_RULES. Values outside the
    plausible range are replaced with the median of valid values for the
    same calendar month (not a single global value), so imputed values
    respect seasonality. Zero traffic is flagged but not imputed, because
    traffic_volume is the prediction target in Part 3.
    """
    df = df.copy()
    month = df["date_time"].dt.month

    for column, (low, high, reason) in rules.items():
        invalid = pd.Series(False, index=df.index)
        if low is not None:
            invalid |= df[column] < low
        if high is not None:
            invalid |= df[column] > high

        n_invalid = int(invalid.sum())
        if n_invalid == 0:
            logger.info("%s: no implausible values found", column)
            continue

        # Medians per calendar month, from valid values only
        monthly_median = df.loc[~invalid, column].groupby(month[~invalid]).median()
        global_median = df.loc[~invalid, column].median()
        logger.debug("%s: monthly medians used for imputation: %s",
                     column, monthly_median.round(2).to_dict())

        if pd.api.types.is_integer_dtype(df[column]):
            df[column] = df[column].astype(float)

        # Fill each invalid value with its own month's median
        for m in sorted(month[invalid].unique()):
            mask = invalid & (month == m)
            if m in monthly_median.index:
                value = monthly_median[m]
            else:
                value = global_median
                logger.warning("%s: no valid values for month %d; global median %.2f used instead",
                               column, m, value)
            df.loc[mask, column] = value
            logger.debug("%s: month %d: %d value(s) imputed with %.2f",
                         column, m, int(mask.sum()), value)

        logger.warning("%s: %d value(s) %s [%s, %s] imputed with monthly median",
                       column, n_invalid, reason, low, high)

    # Zero traffic: implausible but kept, since imputing the target would
    # invent values for the Part 3 models to learn from
    n_zero = int((df["traffic_volume"] == 0).sum())
    if n_zero > 0:
        logger.warning("traffic_volume: %d hour(s) with zero traffic (likely sensor outage); "
                       "kept and flagged, not imputed", n_zero)
    else:
        logger.info("traffic_volume: no zero-traffic hours found")
    return df


def save_data(df, path=CLEANED_DATA_PATH):
    """Save a DataFrame to CSV, creating the output folder if needed.

    Logs an INFO message with the path, rows and columns on success.
    On failure, logs an ERROR and re-raises so the entry point can stop
    the pipeline gracefully.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except PermissionError:
        logger.error("Permission denied when writing %s (is the file open in another program?)",
                     path)
        raise
    except OSError:
        logger.error("Could not write output file %s", path)
        raise

    logger.info("Saved data to %s: %d rows, %d columns", path, df.shape[0], df.shape[1])
    return path