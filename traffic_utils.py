"""Helpers for the traffic forecasting app.

Nothing in this file imports Streamlit, so the logic can be tested on its own.
Every rule here mirrors the notebook:

* "now" is the latest hourly reading (time t).
* traffic_lag_1 / _23 / _24 are the readings at t-1h, t-23h and t-24h.
* prediction_hour / prediction_day / prediction_weekend describe t+1h,
  the hour the model forecasts (so 23:00 on a Sunday forecasts Monday 00:00).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SHORT_DAYS = [d[:3] for d in WEEKDAYS]

# Column order the model was trained with (also stored in model_info.pkl).
FEATURES = [
    "traffic_volume",
    "traffic_lag_1",
    "traffic_lag_23",
    "traffic_lag_24",
    "prediction_hour",
    "prediction_day",
    "prediction_weekend",
]

# Highest hourly volume in the dataset (df.describe() in the notebook).
MAX_TRAINING_VOLUME = 7280

# From the notebook: readings at or after this time are the held-out test period.
# Dates after it were never seen during training.
TEST_START = pd.Timestamp("2017-12-06 02:00")

# Traffic levels use the dataset's quartiles (25% = 1193, 50% = 3380, 75% = 4933).
# Each entry: (exclusive upper bound, label, colour).
CONGESTION_LEVELS = [
    (1193, "Light", "#2E7D5B"),
    (3380, "Moderate", "#8A6D00"),
    (4933, "Busy", "#C2610C"),
    (float("inf"), "Heavy", "#B3261E"),
]


def congestion_level(volume: float) -> tuple[str, str]:
    """Return (label, colour) for an hourly vehicle count."""
    for upper, label, colour in CONGESTION_LEVELS:
        if volume < upper:
            return label, colour
    return CONGESTION_LEVELS[-1][1], CONGESTION_LEVELS[-1][2]


# --------------------------------------------------------------------------
# Single prediction (manual inputs)
# --------------------------------------------------------------------------

def next_hour_context(day: int, hour: int) -> tuple[int, int, int]:
    """Hour, weekday (0 = Monday) and weekend flag of the hour AFTER (day, hour)."""
    pred_hour = (hour + 1) % 24
    pred_day = (day + (1 if hour == 23 else 0)) % 7
    return pred_hour, pred_day, int(pred_day >= 5)


def clock_label(day: int, hour: int, hours_back: int = 0) -> str:
    """Readable time such as 'Mon 08:00', counting `hours_back` hours before (day, hour)."""
    total = day * 24 + hour - hours_back
    return f"{SHORT_DAYS[(total // 24) % 7]} {total % 24:02d}:00"


def build_input_row(
    volume: float,
    lag_1: float,
    lag_23: float,
    lag_24: float,
    day: int,
    hour: int,
    feature_order: list[str] | None = None,
) -> pd.DataFrame:
    """One-row DataFrame in exactly the shape the saved pipeline expects.

    `day` (0 = Monday) and `hour` (0-23) describe the latest reading.
    """
    pred_hour, pred_day, weekend = next_hour_context(day, hour)
    row = {
        "traffic_volume": float(volume),
        "traffic_lag_1": float(lag_1),
        "traffic_lag_23": float(lag_23),
        "traffic_lag_24": float(lag_24),
        "prediction_hour": pred_hour,
        "prediction_day": pred_day,
        "prediction_weekend": weekend,
    }
    return pd.DataFrame([row])[list(feature_order or FEATURES)]


# --------------------------------------------------------------------------
# Backtesting against the real dataset
# --------------------------------------------------------------------------

def load_history(source) -> pd.Series:
    """Read the raw CSV into a Series of traffic_volume indexed by date_time.

    Same clean-up as the notebook: sort by time and keep one row per timestamp.
    `source` can be a path or an uploaded file object.
    """
    if hasattr(source, "seek"):
        source.seek(0)
    df = pd.read_csv(source)
    missing = {"date_time", "traffic_volume"} - set(df.columns)
    if missing:
        raise ValueError(
            "The CSV must contain 'date_time' and 'traffic_volume' columns "
            f"(missing: {', '.join(sorted(missing))})."
        )
    df = df[["date_time", "traffic_volume"]].copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time", kind="stable").drop_duplicates(subset="date_time")
    return df.set_index("date_time")["traffic_volume"].astype(float)


def build_features(history: pd.Series, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Model inputs (plus the actual next-hour value) for each reading time."""
    hour = pd.Timedelta(hours=1)
    pred_time = times + hour
    out = pd.DataFrame(index=times)
    out["traffic_volume"] = history.reindex(times).to_numpy()
    out["traffic_lag_1"] = history.reindex(times - 1 * hour).to_numpy()
    out["traffic_lag_23"] = history.reindex(times - 23 * hour).to_numpy()
    out["traffic_lag_24"] = history.reindex(times - 24 * hour).to_numpy()
    out["prediction_hour"] = pred_time.hour.to_numpy()
    out["prediction_day"] = pred_time.dayofweek.to_numpy()
    out["prediction_weekend"] = (pred_time.dayofweek.to_numpy() >= 5).astype(int)
    out["actual_next_hour"] = history.reindex(pred_time).to_numpy()
    return out


def backtest_day(model, history: pd.Series, day: date, feature_order: list[str] | None = None) -> pd.DataFrame:
    """Forecast every hour of `day` and pair it with what really happened.

    Hours with a gap in the sensor data (missing lags or missing actual value)
    are skipped, as they were when the model was trained.
    """
    times = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
    feats = build_features(history, times).dropna()
    if feats.empty:
        return pd.DataFrame(columns=["forecast_for", "actual", "predicted"])
    order = list(feature_order or FEATURES)
    predicted = np.clip(model.predict(feats[order]), 0, None)
    return pd.DataFrame(
        {
            "forecast_for": feats.index + pd.Timedelta(hours=1),
            "actual": feats["actual_next_hour"].to_numpy(),
            "predicted": predicted.astype(float),
        }
    )


def score(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Mean absolute error and root mean squared error."""
    err = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}
