"""Task 6.3: FastAPI deployment mock-up serving the champion models.

Run from the part3_machine_learning folder:
    python -m uvicorn deployment.app:app
then open http://127.0.0.1:8000/docs to try the API.
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

import data_prep
import tracking

logger = logging.getLogger(__name__)

LOG_PATH = Path(__file__).resolve().parent / "api.log"
REGRESSOR_NAME = "traffic_volume_regressor"
CLASSIFIER_NAME = "traffic_high_risk_classifier"
ALIAS = "champion"
# Part 2 congestion quartile thresholds (vehicles per hour)
CONGESTION_THRESHOLDS = {"Low": 1248.5, "Medium": 3427, "High": 4952}
HIGH_RISK_THRESHOLD = 0.5
PRECIPITATION = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
LOW_VISIBILITY = {"Fog", "Mist", "Haze", "Smoke"}
DISCLAIMER = ("high_risk is a proxy (High/Severe congestion with severe or "
              "low-visibility weather), not a prediction of actual accidents.")

MODELS = {}


class Weather(str, Enum):
    clear = "Clear"
    clouds = "Clouds"
    rain = "Rain"
    drizzle = "Drizzle"
    snow = "Snow"
    thunderstorm = "Thunderstorm"
    squall = "Squall"
    mist = "Mist"
    fog = "Fog"
    haze = "Haze"
    smoke = "Smoke"


class TrafficInput(BaseModel):
    """One hour of conditions to predict for."""
    date_time: datetime = Field(examples=["2018-03-05T17:00:00"])
    weather: Weather = Field(examples=["Snow"])
    temp_celsius: float = Field(ge=-40, le=45, examples=[-1.0])
    clouds_all: int = Field(default=75, ge=0, le=100)
    rain_1h: float = Field(default=0.0, ge=0, le=100)
    snow_1h: float = Field(default=0.0, ge=0, le=10)
    is_holiday: bool = False


class TrafficPrediction(BaseModel):
    predicted_traffic_volume: int
    congestion_category: str
    high_risk_probability: float
    high_risk: bool
    model_versions: dict
    note: str


def setup_logging():
    """Log API events to deployment/api.log as well as the console.

    Uvicorn configures its own logging, so handlers are attached to this
    project's loggers rather than the root logger.
    """
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    for name in (__name__, "tracking"):
        named = logging.getLogger(name)
        named.setLevel(logging.INFO)
        named.handlers.clear()
        named.addHandler(file_handler)
        named.addHandler(console_handler)
        named.propagate = False


def load_champion(client, name):
    """Load the version of a registered model that has the 'champion' alias."""
    version = client.get_model_version_by_alias(name, ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{name}@{ALIAS}")
    logger.info("Loaded %s v%s (%s)", name, version.version, ALIAS)
    return model, f"{name} v{version.version}"


@asynccontextmanager
async def lifespan(app):
    """Load the champion models once when the API starts."""
    setup_logging()
    tracking.setup_mlflow()
    client = MlflowClient()
    try:
        MODELS["regressor"], MODELS["regressor_version"] = load_champion(
            client, REGRESSOR_NAME)
        MODELS["classifier"], MODELS["classifier_version"] = load_champion(
            client, CLASSIFIER_NAME)
    except mlflow.exceptions.MlflowException:
        logger.error("Champion models not found; run register_models.py first",
                     exc_info=True)
        raise
    yield
    MODELS.clear()


app = FastAPI(title="I-94 Traffic Prediction API",
              description="Deployment mock-up for the Smart City Traffic capstone.",
              lifespan=lifespan)


def build_features(item):
    """Turn the request into the 26 model features used in training."""
    hour, day = item.date_time.hour, item.date_time.weekday()
    weather = item.weather.value
    row = {feature: 0 for feature in data_prep.FEATURES}
    row.update({
        "hour": hour, "day_of_week": day, "month": item.date_time.month,
        "is_weekend": int(day >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * day / 7),
        "dow_cos": np.cos(2 * np.pi * day / 7),
        "is_holiday": int(item.is_holiday),
        f"weather_{weather}": 1,
        "is_precipitation": int(weather in PRECIPITATION),
        "is_low_visibility": int(weather in LOW_VISIBILITY),
        "temp_celsius": item.temp_celsius, "clouds_all": item.clouds_all,
        "rain_1h_log": np.log1p(item.rain_1h), "snow_1h": item.snow_1h,
    })
    return pd.DataFrame([row])[data_prep.FEATURES]


def congestion_category(volume):
    for category, upper in CONGESTION_THRESHOLDS.items():
        if volume <= upper:
            return category
    return "Severe"


@app.get("/health")
def health():
    """Check the API is running and which model versions it serves."""
    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {"status": "ok",
            "regressor": MODELS["regressor_version"],
            "classifier": MODELS["classifier_version"]}


@app.post("/predict", response_model=TrafficPrediction)
def predict(item: TrafficInput):
    """Predict traffic volume, congestion level and proxy risk for one hour."""
    features = build_features(item)
    volume = float(MODELS["regressor"].predict(features)[0])
    risk = float(MODELS["classifier"].predict_proba(features)[0, 1])
    result = TrafficPrediction(
        predicted_traffic_volume=round(volume),
        congestion_category=congestion_category(volume),
        high_risk_probability=round(risk, 3),
        high_risk=risk >= HIGH_RISK_THRESHOLD,
        model_versions={"regressor": MODELS["regressor_version"],
                        "classifier": MODELS["classifier_version"]},
        note=DISCLAIMER,
    )
    logger.info("Prediction for %s %s: volume=%s (%s), risk=%.3f",
                item.date_time, item.weather.value,
                result.predicted_traffic_volume, result.congestion_category, risk)
    return result