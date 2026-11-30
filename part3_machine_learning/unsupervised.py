"""Task 2: K-means clustering of traffic conditions and association rule mining."""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import data_prep

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PART3_DIR / "outputs" / "task2_unsupervised"
LOG_PATH = PART3_DIR / "unsupervised.log"
RANDOM_STATE = 42

# Same order as WEATHER_SEVERITY in Part 2 pipeline.py (most severe first)
WEATHER_SEVERITY = ["Thunderstorm", "Squall", "Snow", "Rain", "Drizzle", "Fog",
                    "Mist", "Haze", "Smoke", "Clouds", "Clear"]
CLUSTER_FEATURES = ["hour_sin", "hour_cos", "weather_severity", "traffic_volume"]
K_RANGE = range(2, 9)
SILHOUETTE_SAMPLE = 10000  # full silhouette on 40k rows needs too much memory

# Discretisation for association rules
TIME_BINS = [-1, 5, 9, 14, 18, 23]
TIME_LABELS = ["night", "am_peak", "midday", "pm_peak", "evening"]
WEATHER_GROUPS = {
    "Thunderstorm": "severe", "Squall": "severe", "Snow": "severe",
    "Fog": "low_visibility", "Mist": "low_visibility",
    "Haze": "low_visibility", "Smoke": "low_visibility",
    "Rain": "precipitation", "Drizzle": "precipitation",
    "Clouds": "cloudy", "Clear": "clear",
}
MIN_SUPPORT = 0.005   # itemset must cover at least 0.5% of hours (about 200)
MIN_LIFT = 1.0
TOP_RULES_PER_LEVEL = 3


def setup_logging(debug=False):
    """Send log records to the console and to unsupervised.log."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.addHandler(console_handler)
    root.addHandler(file_handler)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def save_figure(fig, filename):
    """Save a figure to the Task 2 output folder and close it."""
    path = OUTPUT_DIR / filename
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save figure to %s", path, exc_info=True)
        raise
    finally:
        plt.close(fig)
    logger.info("Saved figure to %s", path)


def save_table(df, filename):
    """Save a table to the Task 2 output folder."""
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    logger.info("Saved table to %s", path)


# ---------- K-means clustering ----------

def add_weather_severity(df):
    """Score weather from 0 (Clear) to 10 (Thunderstorm)."""
    scores = {w: len(WEATHER_SEVERITY) - 1 - i for i, w in enumerate(WEATHER_SEVERITY)}
    df["weather_severity"] = df["weather_main"].map(scores)
    return df


def choose_k(X):
    """Fit K-means for each k and pick the k with the highest silhouette score."""
    rows = []
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        score = silhouette_score(X, model.labels_, sample_size=SILHOUETTE_SAMPLE,
                                 random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": score})
        logger.info("k=%s: inertia=%.0f, silhouette=%.3f", k, model.inertia_, score)
    selection = pd.DataFrame(rows)
    best_k = int(selection.loc[selection["silhouette"].idxmax(), "k"])
    logger.info("Selected k=%s (highest silhouette)", best_k)
    return best_k, selection


def plot_k_selection(selection, best_k):
    """Elbow plot and silhouette plot side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(selection["k"], selection["inertia"], marker="o")
    ax1.set(title="Elbow method", xlabel="Number of clusters (k)",
            ylabel="Inertia (within-cluster sum of squares)")
    ax2.plot(selection["k"], selection["silhouette"], marker="o")
    ax2.axvline(best_k, color="grey", linestyle="--", label=f"Selected k = {best_k}")
    ax2.set(title="Silhouette score", xlabel="Number of clusters (k)",
            ylabel="Silhouette score (sample of 10,000 hours)")
    ax2.legend()
    save_figure(fig, "01_kmeans_k_selection.png")


def profile_clusters(df):
    """Describe each cluster so it can be named in plain language."""
    groups = df.groupby("cluster")
    # Circular mean of hour, so 23:00 and 01:00 average to midnight, not noon
    mean_angle = np.arctan2(groups["hour_sin"].mean(), groups["hour_cos"].mean())
    profile = pd.DataFrame({
        "hours": groups.size(),
        "pct_of_hours": (100 * groups.size() / len(df)).round(1),
        "typical_hour": (np.degrees(mean_angle) % 360 / 15).round(1),
        "mean_traffic_volume": groups["traffic_volume"].mean().round(0),
        "mean_weather_severity": groups["weather_severity"].mean().round(1),
        "most_common_weather": groups["weather_main"].agg(lambda s: s.mode()[0]),
        "pct_weekend": (100 * groups["is_weekend"].mean()).round(1),
        "pct_high_risk": (100 * groups["high_risk"].mean()).round(1),
    }).reset_index()
    return profile.sort_values("mean_traffic_volume").reset_index(drop=True)


def plot_clusters(df):
    """Traffic volume by hour, coloured by cluster."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sample = df.sample(n=8000, random_state=RANDOM_STATE)
    jitter = np.random.default_rng(RANDOM_STATE).uniform(-0.3, 0.3, len(sample))
    scatter = ax.scatter(sample["hour"] + jitter, sample["traffic_volume"],
                         c=sample["cluster"], cmap="tab10", s=4, alpha=0.6)
    ax.set(title="K-means clusters of traffic conditions (sample of 8,000 hours)",
           xlabel="Hour of day", ylabel="Traffic volume (vehicles per hour)",
           xticks=range(0, 24, 2))
    ax.legend(*scatter.legend_elements(), title="Cluster",
              bbox_to_anchor=(1.01, 1), loc="upper left")
    save_figure(fig, "02_kmeans_clusters.png")


def run_clustering(df):
    """Scale features, choose k, fit the final model and profile clusters."""
    df = add_weather_severity(df)
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    best_k, selection = choose_k(X)
    plot_k_selection(selection, best_k)
    save_table(selection.round(3), "kmeans_k_selection.csv")

    final = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    df["cluster"] = final.fit_predict(X)
    profile = profile_clusters(df)
    logger.info("Cluster profiles (sorted by mean volume):\n%s",
                profile.to_string(index=False))
    save_table(profile, "kmeans_cluster_profiles.csv")
    plot_clusters(df)


# ---------- Association rules ----------

def build_transactions(df):
    """Turn each hour into a set of items such as 'time=am_peak'."""
    time_band = pd.cut(df["hour"], bins=TIME_BINS, labels=TIME_LABELS).astype(str)
    day_type = pd.Series("weekday", index=df.index)
    day_type[df["is_weekend"] == 1] = "weekend"
    day_type[df["is_holiday"] == 1] = "holiday"
    items = pd.DataFrame({
        "time": time_band,
        "day": day_type,
        "weather": df["weather_main"].map(WEATHER_GROUPS),
        "congestion": df["congestion_category"],
    })
    unmapped = items["weather"].isna().sum()
    if unmapped:
        logger.warning("%s hours have weather not in WEATHER_GROUPS; dropped", unmapped)
        items = items.dropna()
    return pd.get_dummies(items, prefix_sep="=").astype(bool)


def is_congestion_item(itemset):
    return any(item.startswith("congestion=") for item in itemset)


def mine_rules(transactions):
    """Apriori, then keep rules of the form {conditions} -> {congestion level}."""
    itemsets = apriori(transactions, min_support=MIN_SUPPORT, use_colnames=True)
    logger.info("Apriori found %s frequent itemsets (min support %.3f)",
                len(itemsets), MIN_SUPPORT)
    rules = association_rules(itemsets, metric="lift", min_threshold=MIN_LIFT)
    congestion_rules = rules[
        rules["consequents"].apply(lambda s: len(s) == 1 and is_congestion_item(s))
        & ~rules["antecedents"].apply(is_congestion_item)
    ].copy()
    congestion_rules["if"] = congestion_rules["antecedents"].apply(
        lambda s: " AND ".join(sorted(s)))
    congestion_rules["then"] = congestion_rules["consequents"].apply(
        lambda s: next(iter(s)))
    columns = ["if", "then", "support", "confidence", "lift"]
    congestion_rules = (congestion_rules[columns]
                        .sort_values("lift", ascending=False)
                        .round(3).reset_index(drop=True))
    logger.info("Kept %s rules that predict a congestion level", len(congestion_rules))
    return congestion_rules


def top_rules_per_level(rules):
    """Highest-lift rules for each congestion level, for the report."""
    return (rules.groupby("then", group_keys=False)
            .head(TOP_RULES_PER_LEVEL)
            .sort_values(["then", "lift"], ascending=[True, False])
            .reset_index(drop=True))


def run_association_rules(df):
    transactions = build_transactions(df)
    rules = mine_rules(transactions)
    save_table(rules, "association_rules_all.csv")
    top = top_rules_per_level(rules)
    logger.info("Top rules per congestion level:\n%s", top.to_string(index=False))
    save_table(top, "association_rules_top.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="Task 2 unsupervised learning.")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.debug)
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df = data_prep.load_featured_data()
        df = data_prep.add_proxy_label(df)
        run_clustering(df)
        run_association_rules(df)
    except Exception:
        logger.error("Task 2 could not complete; exiting.", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()