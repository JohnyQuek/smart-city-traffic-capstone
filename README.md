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
| `part2_python/` | Python data pipeline, feature engineering, visualisations and CLI app |
| `part2_python/part2_report.pdf` | Part 2 report: methodology and findings |
| `part3_machine_learning/` | Part 3 deliverable (`capstone_part3`): machine learning models, MLOps and responsible AI *(in progress)* |
| `part3_machine_learning/responsible_ai_report.pdf` | Part 3 Task 7 report: bias, fairness, governance and sustainability |

## Tools used

- **Part 1:** SQLite (DB Browser for SQLite), Microsoft Excel, Power BI Desktop
- **Part 2:** Python 3.13 (pandas, NumPy, Matplotlib, argparse, logging)
- **Part 3:** Python 3.13 (pandas, NumPy, SciPy, Matplotlib, scikit-learn, mlxtend, TensorFlow/Keras, SHAP, MLflow, FastAPI, Uvicorn, argparse, logging)

## Part 2 – Python Data Pipeline

### How to reproduce Part 2

1. **Get the code:** clone or download this repository.
2. **Install Python 3.13** (tested with 3.13.5).
3. **Install the libraries.** From the `part2_python` folder:
   ```
   python -m pip install -r requirements.txt
   ```
4. **Run the pipeline** (reads `data/raw/Metro_Interstate_Traffic_Volume.csv`):
   ```
   python main.py           # normal run (INFO and above)
   python main.py --debug   # debug run (also shows DEBUG messages)
   ```
   This cleans the data, engineers features, saves both datasets to
   `output/`, saves four figures to `figures/` and writes `pipeline.log`.
5. **Query the results with the CLI app** (see Task 4 below), e.g.:
   ```
   python cli_app/traffic_cli.py compare
   ```

All paths are worked out relative to the scripts, so commands work from any
folder, as long as the repository's folder structure is kept.

### Outputs

| Location | Contents |
|---|---|
| `output/cleaned_traffic.csv` | Cleaned data: 40,575 rows (one per hour), 10 columns |
| `output/featured_traffic.csv` | Cleaned data plus engineered features: 40,575 rows, 37 columns |
| `figures/` | Four PNG visualisations (see below) |
| `pipeline.log` | Sample log from a normal pipeline run (INFO and WARNING) |
| `pipeline_debug.log` | Sample log from a `--debug` run, including DEBUG intermediate values |
| `cli_app/cli.log` | Sample CLI session log, including invalid-input examples |

### Module structure

| File | Role |
|---|---|
| `main.py` | Pipeline entry point: configures logging, runs all stages in order |
| `pipeline.py` | Task 1: load, validate, clean and save data |
| `feature_engineering.py` | Task 2: create ML-ready features |
| `visualizations.py` | Task 3: create and save Matplotlib figures |
| `cli_app/traffic_cli.py` | Task 4: command-line app for querying the processed data (separate entry point) |
| `requirements.txt` | Pinned library versions |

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
| `03_traffic_by_weather.png` | Average traffic by weather condition, with the number of hours behind each average (conditions with < 30 hours shown in grey) |
| `04_severe_congestion_heatmap.png` | % of hours in the 'Severe' category by day of week and hour: weekday peaks 06:00–08:00 and 15:00–17:00 |

Interpretations of each figure are in the Part 2 report.

### Mini traffic analytics app (Task 4)

Queries the processed dataset (`output/featured_traffic.csv`), so run
`python main.py` first. From the `part2_python` folder:

```
python cli_app/traffic_cli.py --help
```

| Command | Example | Returns |
|---|---|---|
| `query` | `python cli_app/traffic_cli.py query --datetime "2016-07-04 14:00"` | Traffic volume, congestion category, weather, temperature and holiday for a specific hour |
| `peak` | `python cli_app/traffic_cli.py peak --top 5 --days weekday` | The busiest hours of the day by average traffic, with % of hours in severe congestion (`--days`: all, weekday, weekend) |
| `compare` | `python cli_app/traffic_cli.py compare` | Weekday vs weekend: average traffic, busiest hour and % severe congestion |
| `recommend` | `python cli_app/traffic_cli.py recommend --day Fri --start-hour 7 --end-hour 18` | Quietest travel windows for a day of the week, hours to avoid, and a plain-language recommendation |

Add `--debug` before the command (e.g. `python cli_app/traffic_cli.py --debug peak`)
to show DEBUG messages.

**Invalid input** (e.g. a malformed date such as `2016-13-45 14:00`, `--top 0`,
an unknown day, or a start hour after the end hour) produces a clear ERROR
message and exits without a traceback.

### Logging configuration

- Every module uses its own logger: `logging.getLogger(__name__)`.
- Handlers are configured **only** in the entry points (`main.py` and
  `cli_app/traffic_cli.py`) and attached to the top-level logger, so all module
  loggers propagate to them. Messages are never logged through the root logger
  directly.
- Format: `timestamp - module name - level - message`
- **Pipeline (`main.py`):** logs to **both** the console and
  `part2_python/pipeline.log` (overwritten on each run, UTF-8). Matplotlib's own
  logger is limited to WARNING so that debug runs show only this project's
  messages.
- **CLI app (`traffic_cli.py`):** logs INFO and above to `cli_app/cli.log`
  (appended, as an audit trail of every command and its arguments); only
  WARNING and above appear on the console, so users see the answers plus any
  problems. `print()` is used only for the answers to user commands.
- Levels:

| Level | Used for |
|---|---|
| DEBUG | Intermediate values (e.g. monthly medians, quartile thresholds, scaling means/standard deviations, peak hours); shown only with `--debug` |
| INFO | Normal milestones (data loaded, step completed, dataset shape before/after feature engineering, file and figure saved with path, CLI command invoked with arguments) |
| WARNING | Recoverable changes or issues (rows dropped, merged or imputed, with counts and reasons; CLI query with no matching record) |
| ERROR | Failures that stop the pipeline (logged with traceback before a graceful exit); invalid CLI input (clear message, no traceback) |

## Part 3 – Machine Learning *(in progress)*

The `part3_machine_learning/` folder is the Part 3 deliverable (named
`capstone_part3` in the brief).

> **Proxy label disclaimer:** no accident dataset was provided. The
> classification models predict a **proxy accident-risk label**, defined in the
> brief as High/Severe congestion occurring together with severe weather
> (Thunderstorm, Squall, Snow) or low-visibility weather (Fog, Mist, Haze,
> Smoke). It demonstrates the classification workflow only and **must not be
> interpreted as a prediction of actual accidents**.

### How to reproduce Part 3

Run Part 2 first (`part2_python/main.py`), because Part 3 reads
`part2_python/output/featured_traffic.csv`. Then, from `part3_machine_learning`,
run the scripts in this order (later tasks reuse earlier models):

```
python -m pip install -r requirements.txt
python train_supervised.py          # Task 1 (+ MLflow tracking)
python unsupervised.py              # Task 2
python deep_learning.py             # Task 3 (+ MLflow tracking; about 2 minutes on a CPU)
python recommendation_system/recommender.py --day Fri --start-hour 7 --end-hour 18   # Task 5
python register_models.py           # Task 6.1
python -m deployment.test_api       # Task 6.3 (smoke test, no server needed)
python -m monitoring.monitor        # Tasks 6.4–6.5
python bias_analysis.py             # Task 7
```

To browse the tracked experiments and registered models (Tasks 4 and 6):

```
python -m mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

then open http://127.0.0.1:5000. To run the API server (Task 6.3):

```
python -m uvicorn deployment.app:app
```

then open http://127.0.0.1:8000/docs. Press `Ctrl+C` in the terminal to stop
either server. (`python -m` is used because, with a per-user Python install on
Windows, the `mlflow` and `uvicorn` commands are not on the PATH.)

### Module structure

| File | Role |
|---|---|
| `data_prep.py` | Shared data preparation: proxy label, 26-feature set, chronological 80/20 split |
| `tracking.py` | Shared MLflow set-up: local tracking store, experiment names |
| `train_supervised.py` | Task 1 entry point: trains, evaluates, saves and tracks the supervised models |
| `unsupervised.py` | Task 2 entry point: K-means clustering and association rule mining |
| `deep_learning.py` | Task 3 entry point: LSTM for traffic volume (tracked), SHAP explanations |
| `recommendation_system/recommender.py` | Task 5 entry point: travel-timing recommendation CLI |
| `register_models.py` | Task 6.1 entry point: MLflow Model Registry versions and champion alias |
| `deployment/app.py` | Task 6.3: FastAPI app serving the champion models |
| `deployment/test_api.py` | Task 6.3: smoke test of the API with example and invalid requests |
| `monitoring/monitor.py` | Tasks 6.4–6.5 entry point: drift monitoring, PASS/ALERT status and dashboard |
| `bias_analysis.py` | Task 7 entry point: data coverage and model error by condition |
| `requirements.txt` | Pinned library versions |

### Data split

Hours are split **by time**, not at random, so that models are tested on a
later period than they were trained on: train = 2 Oct 2012 – 26 Oct 2017
(32,460 hours), test = 26 Oct 2017 – 30 Sep 2018 (8,115 hours). The high-risk
rate is 7.16% in train and 9.98% in test, because the test period contains a
snowy winter; this is logged as a WARNING.

### Task 1 – Supervised models

Both models use the same 26 features: time (`hour`, `day_of_week`, `month`,
`is_weekend`, `is_holiday`), cyclical encodings (`hour_sin/cos`,
`dow_sin/cos`) and weather (11 one-hot columns, `is_precipitation`,
`is_low_visibility`, `temp_celsius`, `clouds_all`, `rain_1h_log`, `snow_1h`).
Scaling is fitted on the training set only.

| Task | Model | Accuracy | Precision | Recall | F1 | ROC AUC | MAE | R² |
|---|---|---|---|---|---|---|---|---|
| Classification | Logistic regression | 0.959 | 0.710 | 0.993 | 0.828 | 0.994 | | |
| Classification | Random forest | 0.984 | 0.864 | 0.995 | 0.925 | 0.997 | | |
| Regression | Linear regression | | | | | | 801 | 0.735 |
| Regression | Random forest | | | | | | 239 | 0.957 |

Models are saved to `models/` (compressed `.joblib`), with the table above in
`models/supervised_metrics.csv`.

### Task 2 – Unsupervised learning

- **K-means:** clusters hours on hour of day (sine/cosine), weather severity
  (0 = Clear … 10 = Thunderstorm) and traffic volume. k = 7 was chosen by the
  highest silhouette score (0.414).
- **Association rules:** Apriori on time band, day type and weather group,
  keeping rules that predict a congestion level; top 3 rules by lift per level.

Outputs are in `outputs/task2_unsupervised/` (2 figures, 4 CSV tables).

### Task 3 – Deep learning with explainability

- **LSTM:** predicts next-hour traffic volume from the previous 24 hours
  (volume, time encodings, holiday, temperature and weather flags). Only
  windows of 25 consecutive hours are used, so the model never learns across
  gaps in the data (11,680 target hours skipped, logged as a WARNING).
  Architecture: LSTM(64) → Dense(32, ReLU) → Dense(1), Adam, MSE loss, early
  stopping on the last 10% of training windows. Saved as
  `models/lstm_traffic_volume.keras`.
- **Comparison on the same 7,686 test hours:**

| Model | MAE | R² |
|---|---|---|
| LSTM (24-hour history) | 162 | 0.985 |
| Random forest (Task 1) | 240 | 0.956 |
| Naive: previous hour's volume | 585 | 0.830 |

- **SHAP:** applied to the Task 1 random forest regressor as a comparable
  tree-based model for the same target and test period (as permitted by the
  brief), because the LSTM's 240 sequential inputs are hard to explain
  directly. TreeExplainer on 500 test hours: global summary, mean importance
  and one local explanation (a weekday 16:00 hour). The random forest does not
  use the previous 24 hours, so SHAP explains the calendar and weather drivers
  of volume rather than the LSTM's use of recent history.

Outputs are in `outputs/task3_deep_learning/` (5 figures, 2 CSV tables).

### Task 4 – Advanced technique: MLflow experiment tracking

Every training run is recorded in a local MLflow tracking store
(`mlflow/mlflow.db`, with model files in `mlflow/artifacts/`):

| Experiment | Runs | Recorded |
|---|---|---|
| `traffic_high_risk_classification` | logistic_regression, random_forest_classifier | All hyperparameters, split settings, accuracy, precision, recall, F1, ROC AUC, model with input example |
| `traffic_volume_regression` | linear_regression, random_forest_regressor, lstm | All hyperparameters, split settings, MAE, R², model; for the LSTM also per-epoch training/validation loss, random forest and naive MAE on the same test hours, and its figures |

Every run logs `n_test_hours`, because the LSTM is scored on 7,686 gap-free
test hours rather than all 8,115. Tree models are logged with
`skops_trusted_types=["sklearn.tree._tree.Tree"]`, as in the course's MLflow
notebook. Why MLflow was chosen, its value and its limitations are discussed in
the Part 3 report.

### Task 5 – Travel-timing recommendation system

The corridor is a single road, so the system recommends **when** to travel
rather than which route. It is a knowledge-based recommender: collaborative
and content-based filtering need users and user–item interactions, which this
dataset does not have.

For the requested day, weather and time range, it:

1. Builds model inputs for each hour, using the typical (median) temperature,
   cloud, rain and snow for that weather in each month it occurs, and averages
   predictions over those months.
2. Predicts **traffic volume** (Task 1 random forest regressor), converted to
   the Part 2 congestion levels, and the **high-risk probability** (Task 1
   random forest classifier). Hours with probability ≥ 50% are flagged.
3. Ranks every window of `--duration` consecutive hours by predicted volume,
   excluding windows that contain a flagged hour, and prints the top 3 with a
   plain-language recommendation and the proxy-label disclaimer.

From `part3_machine_learning`:

```
python recommendation_system/recommender.py --help
```

| Option | Values | Default |
|---|---|---|
| `--day` (required) | Mon, Tue, Wed, Thu, Fri, Sat, Sun | |
| `--weather` | Clear, Clouds, Rain, Drizzle, Snow, Thunderstorm, Mist, Fog, Haze | Clear |
| `--holiday` | flag | off |
| `--start-hour`, `--end-hour` | 0–23 (earliest and latest departure) | 6, 21 |
| `--duration` | hours in the travel window | 1 |

Example results:

| Scenario | Recommended window |
|---|---|
| Friday, clear, 07:00–18:00 | 10:00–11:00 (~4,603 vehicles/hour) |
| Monday, snow, 2-hour window | 20:00–22:00 (~2,231); avoid 06:00–19:00 (flagged high-risk) |
| Saturday, rain, 08:00–20:00 | 08:00–09:00 (~2,853) |
| Wednesday, fog, 05:00–10:00 | 05:00–06:00 (~2,816); avoid 06:00–11:00 |
| Thursday public holiday, clear | 21:00–22:00 (~2,961) |

Like the Part 2 CLI, the recommender prints answers with `print()`, logs every
request at INFO to `recommendation_system/recommender.log` (appended, as an
audit trail), shows only WARNING and above on the console, and rejects invalid
input (e.g. an unknown day, or a start hour after the end hour) with a clear
ERROR message.

### Task 6 – MLOps and deployment simulation

**6.1 Model versioning.** `register_models.py` registers each logged model as a
numbered version in the MLflow Model Registry and gives the best version the
alias `champion` (lowest MAE / highest F1). Already-registered models are
skipped, so reruns do not create duplicates; retraining creates new versions.
The version table is saved to `models/model_versions.csv`:

| Registered model | Version | Model | Key metric | Alias |
|---|---|---|---|---|
| `traffic_volume_regressor` | v1 | Linear regression | MAE 801 | |
| `traffic_volume_regressor` | v2 | Random forest | MAE 239 | `champion` |
| `traffic_high_risk_classifier` | v1 | Logistic regression | F1 0.828 | |
| `traffic_high_risk_classifier` | v2 | Random forest | F1 0.925 | `champion` |

**6.2 Experiment tracking.** See Task 4 (MLflow parameters, metrics, models
and experiments).

**6.3 Deployment.** A FastAPI app (`deployment/app.py`) loads the `champion`
version of both registered models at start-up, so promoting a new version
needs no code change.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | | Status and the model versions being served |
| `POST /predict` | `date_time`, `weather`, `temp_celsius` (required); `clouds_all`, `rain_1h`, `snow_1h`, `is_holiday` (optional) | Predicted volume, congestion category, high-risk probability and flag, model versions, proxy disclaimer |

Inputs are validated by Pydantic (e.g. temperature −40 to 45 °C, weather from
the 11 known conditions); invalid input returns HTTP 422 with a clear message.
Every prediction is logged to `deployment/api.log` (appended). The course
demonstrated deployment with Gradio; FastAPI was used because the brief asks
for an API.

**6.4 Monitoring.** `monitoring/monitor.py` replays the test period month by
month as if it were live data after deployment, and checks the champion
regressor for:

- **Prediction error drift:** monthly MAE vs the MAE at deployment (239.3,
  read from the model's MLflow run). ALERT if above 125%.
- **Feature distribution drift:** two-sample Kolmogorov–Smirnov tests on
  temperature, cloud cover and rain, against the **same calendar month** in
  training (so that normal seasonal change is not flagged). ALERT if p < 0.05
  **and** KS distance D ≥ 0.2; with ~720 hours per month, p alone is below 0.05
  in almost every month, which would cause alert fatigue. `snow_1h` is excluded
  because the gauge records 0 mm in almost all snow hours.

**6.5 Alerting.** Each month is marked **PASS / Normal** or **ALERT / Requires
investigation**; every ALERT is logged as a WARNING with its reasons, and the
latest month sets the system status. Outputs: `monitoring/monitoring_report.csv`
and `monitoring/monitoring_dashboard.png`.

| Month | Status | Reason |
|---|---|---|
| Nov 2017 | ALERT | Temperature drift (D = 0.21) |
| Dec 2017 | ALERT | MAE 344 (1.44× deployment) |
| Jan 2018 | ALERT | MAE 309 (1.29×) |
| Feb–Mar 2018 | PASS | |
| Apr 2018 | ALERT | MAE 312 (1.30×) and temperature drift (D = 0.30) |
| May 2018 | ALERT | Temperature drift (D = 0.26) |
| Jun–Aug 2018 | PASS | |
| Sep 2018 | ALERT | Rain drift (D = 0.23) → **system status: ALERT** |

### Task 7 – Responsible and sustainable AI

`bias_analysis.py` measures data coverage by year and the random forest
models' test-period errors by day type, weather, time of day and season.
Outputs are in `outputs/task7_bias/` (`coverage_by_year.csv`,
`error_by_condition.csv`, `error_by_condition.png`).

Key findings:

- **Coverage:** 77.2% of hours between the first and last record exist; 2014
  (51.4%) and 2015 (41.0%) are largely missing (logged as WARNING).
- **Uneven errors:** holidays (MAE 644, 2.7× overall) and severe weather (393,
  1.6×) are predicted worst, followed by winter and peak hours. Classifier
  precision is 0.94 on weekdays but 0.67 at weekends and 0.51 on holidays.

The full discussion (sampling and coverage limitations, proxy-label risks,
uneven errors, governance and oversight, and environmental and resource
trade-offs) is in **`responsible_ai_report.pdf`**.

Interpretations of all tasks are in the Part 3 report.