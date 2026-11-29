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


def positive_int(text):
    """argparse type: accept only whole numbers of 1 or more."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def filter_day_type(df, days):
    """Keep all days, weekdays only or weekends only."""
    if days == "weekday":
        return df[df["is_weekend"] == 0]
    if days == "weekend":
        return df[df["is_weekend"] == 1]
    return df


def cmd_peak(df, args):
    """Show the busiest hours of the day, by average traffic."""
    subset = filter_day_type(df, args.days)
    hourly = (subset.groupby("hour")
                    .agg(avg_traffic=("traffic_volume", "mean"),
                         severe_share=("congestion_category", lambda c: (c == "Severe").mean() * 100))
                    .sort_values("avg_traffic", ascending=False))
    top = hourly.head(args.top)
    logger.debug("Hourly averages computed for %d hours (%s)", len(hourly), args.days)

    print(f"Top {len(top)} busiest hours ({args.days} days, average traffic):")
    print(f"  {'Rank':<5}{'Hour':<8}{'Avg vehicles/hour':>18}{'% severe':>10}")
    for rank, (hour, row) in enumerate(top.iterrows(), start=1):
        print(f"  {rank:<5}{hour:02d}:00   {row['avg_traffic']:>18,.0f}{row['severe_share']:>9.0f}%")



def cmd_compare(df, args):
    """Compare weekday and weekend traffic."""
    rows = []
    for label, is_weekend in [("Weekday", 0), ("Weekend", 1)]:
        subset = df[df["is_weekend"] == is_weekend]
        hourly = subset.groupby("hour")["traffic_volume"].mean()
        rows.append({
            "label": label,
            "hours": len(subset),
            "average": subset["traffic_volume"].mean(),
            "peak_hour": hourly.idxmax(),
            "peak_value": hourly.max(),
            "severe_share": (subset["congestion_category"] == "Severe").mean() * 100,
        })
        logger.debug("%s: %d hours analysed", label, len(subset))

    weekday, weekend = rows
    difference = (weekend["average"] - weekday["average"]) / weekday["average"] * 100

    print("Weekday vs weekend traffic:")
    print(f"  {'':<26}{'Weekday':>12}{'Weekend':>12}")
    print(f"  {'Hours analysed':<26}{weekday['hours']:>12,}{weekend['hours']:>12,}")
    print(f"  {'Average vehicles/hour':<26}{weekday['average']:>12,.0f}{weekend['average']:>12,.0f}")
    print(f"  {'Busiest hour':<26}{weekday['peak_hour']:>9d}:00{weekend['peak_hour']:>9d}:00")
    print(f"  {'Busiest hour average':<26}{weekday['peak_value']:>12,.0f}{weekend['peak_value']:>12,.0f}")
    print(f"  {'% hours severe congestion':<26}{weekday['severe_share']:>11.1f}%{weekend['severe_share']:>11.1f}%")
    print(f"Weekend traffic averages {abs(difference):.0f}% "
          f"{'lower' if difference < 0 else 'higher'} than weekday traffic.")


class LoggingArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that also logs invalid command-line input as an ERROR.

    argparse rejects bad arguments (e.g. --top 0, an unknown --days value)
    with a short usage message; this records the problem in cli.log too.
    """

    def error(self, message):
        logger.error("Invalid command-line input: %s", message)
        super().error(message)  # prints usage + message, exits with code 2


def build_parser():
    """Define the commands and their arguments."""
    parser = LoggingArgumentParser(description="Query the processed I-94 traffic dataset.")
    parser.add_argument("--debug", action="store_true", help="show DEBUG-level log messages")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query", help="traffic and weather for a specific hour")
    query.add_argument("--datetime", required=True,
                       help='date and hour, format "YYYY-MM-DD HH:MM", e.g. "2016-07-04 14:00"')
    peak = subparsers.add_parser("peak", help="busiest hours of the day (high-traffic periods)")
    peak.add_argument("--top", type=positive_int, default=5,
                      help="number of hours to show (default: 5)")
    peak.add_argument("--days", choices=["all", "weekday", "weekend"], default="all",
                      help="which days to include (default: all)")
    subparsers.add_parser("compare", help="compare weekday and weekend traffic")
    return parser


COMMANDS = {
    "query": cmd_query,
    "peak": cmd_peak,
    "compare": cmd_compare,
}


def main():
    # Logging is set up before parsing so that invalid arguments can be logged
    setup_logging(debug="--debug" in sys.argv)
    args = build_parser().parse_args()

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