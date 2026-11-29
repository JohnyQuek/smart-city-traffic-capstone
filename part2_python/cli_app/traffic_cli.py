"""Task 4: Mini traffic analytics CLI app.

Queries the processed traffic dataset (output/featured_traffic.csv) from the
command line. This script is an entry point, so it configures its own
logging: INFO and above go to cli_app/cli.log (an audit trail of commands and
arguments); only WARNING and above go to the console, so users see the
answers (printed) plus any problems.

Run from the part2_python folder, e.g.:
    python cli_app/traffic_cli.py --help
    python cli_app/traffic_cli.py query --datetime "2016-07-04 14:00"
"""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR.parent / "output" / "featured_traffic.csv"
LOG_FILE = APP_DIR / "cli.log"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
QUERY_DATETIME_FORMAT = "%Y-%m-%d %H:%M"

logger = logging.getLogger(__name__)


class CLIError(Exception):
    """Raised for problems caused by user input or missing data.

    These are logged as a clear ERROR message where they occur; the entry
    point then exits without showing a traceback.
    """


def setup_logging(debug=False):
    """Log INFO+ to cli.log and WARNING+ to the console (DEBUG for both with --debug)."""
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # mode="a": keep a running history of all commands (audit trail)
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG if debug else logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG if debug else logging.WARNING)
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if debug else logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


def load_processed_data(path=DATA_PATH):
    """Load the processed dataset produced by main.py."""
    try:
        df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError as error:
        logger.error("Processed data not found at %s; run 'python main.py' first", path)
        raise CLIError("processed data not found") from error
    logger.info("Loaded processed data: %d rows, %d columns", *df.shape)
    return df


def parse_query_datetime(text):
    """Convert user text to a datetime, or log a clear ERROR and raise CLIError."""
    try:
        return datetime.strptime(text, QUERY_DATETIME_FORMAT)
    except ValueError as error:
        logger.error("Invalid date/time '%s': expected format YYYY-MM-DD HH:MM "
                     "(e.g. 2016-07-04 14:00)", text)
        raise CLIError("invalid date/time") from error


def cmd_query(df, args):
    """Show traffic and weather for a specific hour."""
    target = parse_query_datetime(args.datetime)
    if target.minute != 0:
        target = target.replace(minute=0)
        logger.warning("Data is hourly; showing the record for %s", target.strftime("%Y-%m-%d %H:%M"))

    match = df[df["date_time"] == target]
    if match.empty:
        logger.warning("No record found for %s (outside the data range or in a data gap)",
                       target.strftime("%Y-%m-%d %H:%M"))
        print(f"No traffic record for {target:%Y-%m-%d %H:%M}. "
              f"Data covers {df['date_time'].min():%Y-%m-%d} to {df['date_time'].max():%Y-%m-%d}, "
              f"with some gaps (e.g. Sep 2014 - May 2015).")
        return

    row = match.iloc[0]
    print(f"Traffic on {target:%A %d %B %Y, %H:%M}")
    print(f"  Traffic volume  : {row['traffic_volume']:,} vehicles/hour ({row['congestion_category']} congestion)")
    print(f"  Weather         : {row['weather_main']} ({row['weather_description']})")
    print(f"  Temperature     : {row['temp_celsius']:.1f} °C")
    if row["is_holiday"] == 1:
        # The holiday name is only recorded on the 00:00 record of the date
        same_date = df["date_time"].dt.normalize() == pd.Timestamp(target.date())
        names = df.loc[same_date & (df["holiday"] != "None"), "holiday"]
        print(f"  Public holiday  : {names.iloc[0] if not names.empty else 'Yes'}")


def build_parser():
    """Define the commands and their arguments."""
    parser = argparse.ArgumentParser(description="Query the processed I-94 traffic dataset.")
    parser.add_argument("--debug", action="store_true", help="show DEBUG-level log messages")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query", help="traffic and weather for a specific hour")
    query.add_argument("--datetime", required=True,
                       help='date and hour, format "YYYY-MM-DD HH:MM", e.g. "2016-07-04 14:00"')
    return parser


COMMANDS = {
    "query": cmd_query,
}


def main():
    args = build_parser().parse_args()
    setup_logging(debug=args.debug)

    arguments = {key: value for key, value in vars(args).items() if key != "command"}
    logger.info("Command invoked: %s with arguments %s", args.command, arguments)

    try:
        df = load_processed_data()
        COMMANDS[args.command](df, args)
    except CLIError:
        # Already logged as a clear ERROR where it occurred; exit without a traceback
        sys.exit(1)
    logger.info("Command '%s' completed", args.command)


if __name__ == "__main__":
    main()