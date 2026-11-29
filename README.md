# Capstone Project: Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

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

Output: `part2_python/output/cleaned_traffic.csv`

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

### Logging configuration

- Every module uses its own logger: `logging.getLogger(__name__)`.
- Handlers are configured **only** in the entry point (`main.py`) and attached
  to the top-level logger, so all module loggers propagate to them. Messages are
  never logged through the root logger directly.
- Logs are written to **both** the console and `part2_python/pipeline.log`
  (overwritten on each run, UTF-8).
- Format: `timestamp - module name - level - message`
- Levels:

| Level | Used for |
|---|---|
| DEBUG | Intermediate values (e.g. monthly medians, distinct category values); shown only with `--debug` |
| INFO | Normal milestones (data loaded, step completed, file saved) |
| WARNING | Recoverable changes (rows dropped, merged or imputed, with counts and reasons) |
| ERROR | Failures that stop the pipeline; logged with traceback before a graceful exit |