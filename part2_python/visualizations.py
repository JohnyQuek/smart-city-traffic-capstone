"""Task 3: Visualisations - save Matplotlib figures revealing traffic patterns.

This module only creates its own logger with getLogger(__name__).
Logging handlers are configured in the entry-point script (main.py).
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend: save figures to file, no pop-up windows
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

logger = logging.getLogger(__name__)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Averages based on fewer hours than this are shown in grey as unreliable.
MIN_HOURS_FOR_RELIABLE_MEAN = 30


def save_figure(fig, filename, figures_dir=FIGURES_DIR):
    """Save a figure as PNG, log its path at INFO, and close it.

    On failure, logs an ERROR and re-raises so the entry point can stop
    the pipeline gracefully. The figure is always closed to free memory.
    """
    path = Path(figures_dir) / filename
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save figure to %s", path)
        raise
    finally:
        plt.close(fig)

    logger.info("Saved figure: %s", path)
    return path


def plot_hourly_weekday_weekend(df):
    """Figure 1: average traffic by hour of day, weekdays vs weekends."""
    hourly = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    hourly.columns = ["Weekday", "Weekend"]   # is_weekend: 0 = weekday, 1 = weekend

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly["Weekday"], "-o", markersize=4, label="Weekday (Mon-Fri)")
    ax.plot(hourly.index, hourly["Weekend"], "--s", markersize=4, label="Weekend (Sat-Sun)")
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average traffic volume (vehicles per hour)")
    ax.set_title("Average Hourly Traffic: Weekdays vs Weekends")
    ax.legend()
    ax.grid(alpha=0.3)

    for label in hourly.columns:
        logger.debug("%s peak: %02d:00 with %.0f vehicles on average",
                     label, hourly[label].idxmax(), hourly[label].max())
    return save_figure(fig, "01_hourly_traffic_weekday_weekend.png")


def plot_traffic_distribution(df):
    """Figure 2: histogram of hourly traffic volume, with the quartile
    thresholds that define the congestion categories (Task 2) and the mean."""
    volumes = df["traffic_volume"]
    q1, q2, q3 = volumes.quantile([0.25, 0.50, 0.75]).to_numpy()
    mean = volumes.mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(volumes, bins=50, color="steelblue", edgecolor="white")

    # Quartile threshold lines with labels
    for value, label, style in [(q1, "Q1", ":"), (q2, "Q2 (median)", "--"), (q3, "Q3", ":")]:
        ax.axvline(value, color="black", linestyle=style, linewidth=1.2)
        ax.text(value, ax.get_ylim()[1] * 0.97, f" {label}\n {value:,.0f}", va="top", fontsize=9)
    ax.axvline(mean, color="firebrick", linestyle="-", linewidth=1.2, label=f"Mean ({mean:,.0f})")

    # Congestion category names between the thresholds
    ymax = ax.get_ylim()[1]
    for x, text in [((volumes.min() + q1) / 2, "Low"), ((q1 + q2) / 2, "Medium"),
                    ((q2 + q3) / 2, "High"), ((q3 + volumes.max()) / 2, "Severe")]:
        ax.text(x, ymax * 0.55, text, ha="center", fontsize=10, color="dimgray", fontweight="bold")

    ax.set_xlabel("Traffic volume (vehicles per hour)")
    ax.set_ylabel("Number of hours")
    ax.set_title("Distribution of Hourly Traffic Volume, with Congestion Category Thresholds")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    logger.debug("Traffic volume: mean = %.1f, median = %.1f", mean, q2)
    return save_figure(fig, "02_traffic_volume_distribution.png")


def plot_traffic_by_weather(df):
    """Figure 3: average traffic by weather condition, with the number of
    hours behind each average. Conditions with fewer than
    MIN_HOURS_FOR_RELIABLE_MEAN hours are shown in grey as unreliable."""
    summary = (df.groupby("weather_main")["traffic_volume"]
                 .agg(["mean", "count"])
                 .sort_values("mean"))
    overall_mean = df["traffic_volume"].mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["lightgray" if n < MIN_HOURS_FOR_RELIABLE_MEAN else "steelblue"
              for n in summary["count"]]
    bars = ax.barh(summary.index, summary["mean"], color=colors)
    ax.axvline(overall_mean, color="firebrick", linestyle="--", linewidth=1.2,
               label=f"Overall mean ({overall_mean:,.0f})")

    # Label each bar with its average and number of hours
    for bar, (mean, count) in zip(bars, summary[["mean", "count"]].itertuples(index=False)):
        ax.text(bar.get_width() + 40, bar.get_y() + bar.get_height() / 2,
                f"{mean:,.0f}  (n = {count:,})", va="center", fontsize=9)

    ax.set_xlim(0, summary["mean"].max() * 1.25)
    ax.set_xlabel("Average traffic volume (vehicles per hour)")
    ax.set_ylabel("Weather condition")
    ax.set_title("Average Hourly Traffic by Weather Condition")
    ax.plot([], [], "s", color="lightgray",
            label=f"Fewer than {MIN_HOURS_FOR_RELIABLE_MEAN} hours (unreliable)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    logger.debug("Average traffic by weather: %s", summary["mean"].round(0).to_dict())
    return save_figure(fig, "03_traffic_by_weather.png")


def create_all_figures(df):
    """Create and save all Task 3 figures; log a summary."""
    paths = [
        plot_hourly_weekday_weekend(df),
        plot_traffic_distribution(df),
        plot_traffic_by_weather(df),
    ]
    logger.info("%d figure(s) saved to %s", len(paths), FIGURES_DIR)
    return paths