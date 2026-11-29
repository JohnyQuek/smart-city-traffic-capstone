"""Entry point for the Part 2 traffic analytics pipeline.

This is the only script that configures logging. It sends log messages
to both the console and pipeline.log, then runs each pipeline stage.

Run from the part2_python folder:
    python main.py           # normal run (INFO and above)
    python main.py --debug   # debug run (also shows DEBUG messages)
"""
import argparse
import logging
import sys
from pathlib import Path

import pipeline
import feature_engineering
import visualizations

LOG_FILE = Path(__file__).resolve().parent / "pipeline.log"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger(__name__)


def setup_logging(debug=False):
    """Configure console and file logging for the whole application.

    Handlers are attached to the top-level (root) logger so that the
    module loggers (e.g. 'pipeline') propagate their messages to them.
    Messages are never logged through the root logger directly.
    """
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # mode="w" starts a fresh log for each run; utf-8 handles any characters
    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    # Matplotlib logs many internal DEBUG messages (e.g. font loading);
    # limit it to WARNING so debug runs show only this project's messages.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

def parse_args():
    """Read command-line options."""
    parser = argparse.ArgumentParser(description="Run the traffic analytics pipeline.")
    parser.add_argument("--debug", action="store_true",
                        help="show DEBUG-level log messages")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(debug=args.debug)
    logger.info("Pipeline started (log level: %s)", "DEBUG" if args.debug else "INFO")

    try:
        df = pipeline.load_raw_data()
        df = pipeline.validate_schema(df)
        df = pipeline.standardise_categoricals(df)
        df = pipeline.parse_datetime(df)
        df = pipeline.remove_duplicates(df)
        df = pipeline.handle_outliers(df)
        pipeline.save_data(df)
        df = feature_engineering.build_features(df)
        pipeline.save_data(df, pipeline.FEATURED_DATA_PATH)
        visualizations.create_all_figures(df)
    except Exception:
        # Top-level safety net: log the full error details, then exit
        # gracefully instead of crashing with an unhandled traceback.
        logger.error("Pipeline could not complete; exiting.", exc_info=True)
        sys.exit(1)

    logger.info("Pipeline finished successfully")


if __name__ == "__main__":
    main()