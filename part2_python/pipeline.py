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


def load_raw_data(path=RAW_DATA_PATH):
    """Load the raw traffic CSV file into a DataFrame.
    
    Logs an INFO message with the number of rows and columns on success.
    On failure, logs an ERROR describing the problem and re-raises the
    exception so that the entry point can stop the pipeline gracefully.
    """

    path = Path(path)
    try:
        df = pd.read_csv(path)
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