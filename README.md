# Capstone Project: Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

Traffic analytics on the Metro Interstate Traffic Volume dataset (westbound
I-94, Minneapolis–St Paul, Oct 2012 – Sep 2018).

## Repository structure

| Folder / file | Contents |
|---|---|
| `data/raw/` | Original dataset (`Metro_Interstate_Traffic_Volume.csv`) |
| `part1_data_analytics/sql/` | SQLite database (`traffic.db`) and SQL queries for Task 1 and data preparation |
| `part1_data_analytics/statistics/` | Excel workbook: descriptive statistics, correlation and probability analysis (Tasks 2–3) |
| `part1_data_analytics/powerbi/` | Power BI traffic intelligence dashboard (Task 4) |
| `part1_data_analytics/insights_report.pdf` | Part 1 Data Analytics Insights Report |
| `part2_python/` | Python data pipeline, feature engineering, visualisations and CLI app *(in progress)* |
| `part3_machine_learning/` | Machine learning models, MLOps and responsible AI *(in progress)* |

## Tools used

- **Part 1:** SQLite (DB Browser for SQLite), Microsoft Excel, Power BI Desktop
- **Part 2:** Python 3.13 (pandas, NumPy, Matplotlib, logging)
- **Part 3:** *(to be added)*

## Part 2 – Python Data Pipeline

### How to run

From the `part2_python` folder:

```
python main.py           # normal run (INFO and above)
python main.py --debug   # debug run (also shows DEBUG messages)
```

Outputs:

| Location | Contents |
|---|---|
| `output/cleaned_traffic.csv` | Cleaned data: 40,575 rows (one per hour), 10 columns |
| `output/featured_traffic.csv` | Cleaned data plus engineered features: 40,575 rows, 37 columns |
| `figures/` | Four PNG visualisations (see below) |
| `pipeline.log` | Log of the most recent run |

### Module structure

| File | Role |
|---|---|
| `main.py` | Entry point: configures logging, runs all stages in order |
| `pipeline.py` | Task 1: load, validate, clean and save data |
| `feature_engineering.py` | Task 2: create ML-ready features |
| `visualizations.py` | Task 3: create and save Matplotlib figures |

### Pipeline steps (Task 1)

1. Load raw CSV (`data/raw/`) with specific exception handling
2. Validate schema (all 9 expected columns present)
3. Standardise categorical values (e.g. 'Sky is Clear' → 'sky is clear')
4. Parse and validate `date_time` (format, on-the-hour, chronological order)
5. Remove 17 exact duplicates; merge records sharing a timestamp into one row
   per hour, keeping the most severe weather (40,575 hours)
6. Impute implausible values (0 K temperatures, rainfall > 9,000 mm) with the
   median for the same calendar month; flag zero-traffic hours
7. Save cleaned data

### Engineered features (Task 2)

| Group | Features | Notes |
|---|---|---|
| Time | `hour`, `day_of_week`, `month`, `is_weekend` | `day_of_week`: 0 = Monday … 6 = Sunday |
| Cyclical encoding | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` | Sine/cosine so that e.g. 23:00 and 00:00 are neighbours |
| Holiday | `is_holiday` | 1 for **every hour** of a holiday date (the raw label marks only the 00:00 record) |
| Weather encoding | `weather_<condition>` (11 columns) | One-hot encoding of `weather_main` |
| Weather indicators | `is_precipitation`, `is_low_visibility`, `temp_celsius` | Precipitation: rain, drizzle, snow, thunderstorm, squall. Low visibility: fog, mist, haze, smoke |
| Scaled | `temp_scaled`, `clouds_all_scaled`, `rain_1h_log_scaled` | Z-score (NumPy). `rain_1h` is log-transformed first (log(1 + x)) because it is 0 mm in ~95% of hours |
| Target | `congestion_category` | See below |

**Congestion category logic (data-driven quartiles of `traffic_volume`):**

| Category | Rule | Threshold |
|---|---|---|
| Low | ≤ Q1 | ≤ 1,248.5 |
| Medium | > Q1 and ≤ Q2 | ≤ 3,427 |
| High | > Q2 and ≤ Q3 | ≤ 4,952 |
| Severe | > Q3 | > 4,952 |

Each category holds about 25% of hours. This differs from Part 1's fixed
congestion threshold (> 5,500 vehicles), which identifies congestion by an
absolute standard rather than relative to the data.

**Note on scaling:** means and standard deviations are computed on the full
dataset in Part 2. In Part 3, scaling should be fitted on the training set
only to avoid data leakage.

### Visualisations (Task 3)

Saved to `part2_python/figures/`:

| File | Shows |
|---|---|
| `01_hourly_traffic_weekday_weekend.png` | Average traffic by hour: weekday commuter peaks (07:00, 16:00) vs a flatter weekend midday plateau |
| `02_traffic_volume_distribution.png` | Multi-modal distribution of hourly volume, with congestion quartile thresholds and the mean |
| `03_traffic_by_weather.png` | Average traffic by weather condition, with the number of hours