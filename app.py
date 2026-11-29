

from __future__ import annotations

from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from traffic_utils import (
    CONGESTION_LEVELS,
    FEATURES,
    MAX_TRAINING_VOLUME,
    TEST_START,
    WEEKDAYS,
    backtest_day,
    build_input_row,
    clock_label,
    congestion_level,
    load_history,
    next_hour_context,
    score,
)

st.set_page_config(page_title="Next-hour traffic forecast", page_icon="🚦", layout="wide")

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "traffic_volume_xgboost.pkl"
INFO_PATH = ROOT / "models" / "model_info.pkl"
DATA_PATH = ROOT / "data" / "traffic_volume.csv"  # optional, used by the backtest tab


# --------------------------------------------------------------------------
# Load the model once and reuse it across reruns
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(INFO_PATH)


try:
    model, info = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Put `traffic_volume_xgboost.pkl` and `model_info.pkl` "
        "in a folder named `models` next to `app.py`."
    )
    st.stop()
except Exception as exc:  # most often a library version mismatch
    st.error(
        "The model file could not be loaded. This usually means the installed "
        "scikit-learn or xgboost version differs from the one used for training. "
        "Check the versions in `requirements.txt`."
    )
    st.exception(exc)
    st.stop()

FEATURE_ORDER = info.get("features", FEATURES)


def predict_one(row: pd.DataFrame) -> float:
    """Predict one row and clip at zero (a count cannot be negative)."""
    return max(float(model.predict(row)[0]), 0.0)


# --------------------------------------------------------------------------
# Sidebar: what the model is and what it can't do
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("About the model")
    st.markdown(f"**{info['model_name']}**  \nTarget: {info['prediction_target'].lower()}")
    st.markdown(
        f"- Mean absolute error: **{info['mae']:.0f}** vehicles/hour\n"
        f"- RMSE: **{info['rmse']:.0f}** vehicles/hour\n"
        f"- R²: **{info['r2_score']:.3f}**"
    )
    st.caption("Scores come from the held-out test period (Dec 2017 to Sep 2018).")

    with st.expander("How traffic levels are labelled"):
        lines, lower = [], 0
        for upper, name, _ in CONGESTION_LEVELS:
            if upper == float("inf"):
                lines.append(f"- **{name}**: {lower:,} or more")
            else:
                lines.append(f"- **{name}**: {lower:,} to {int(upper) - 1:,}")
            lower = int(upper) if upper != float("inf") else lower
        st.markdown("\n".join(lines))
        st.caption("Cut-offs are the 25th, 50th and 75th percentiles of the dataset (vehicles per hour).")

    with st.expander("What the model does not know"):
        st.write(
            "It sees only recent traffic counts and the time of day. It has no weather, "
            "holiday or accident data. It was trained on one sensor on I-94 westbound "
            "between Minneapolis and St. Paul, so it should not be used for other roads."
        )

st.title("Next-hour traffic forecast")
st.write(
    "Enter the latest readings from the I-94 sensor and the model predicts how many "
    "vehicles will pass in the following hour."
)

tab_forecast, tab_backtest = st.tabs(["Forecast", "Check against real data"])


# --------------------------------------------------------------------------
# Tab 1: manual forecast
# --------------------------------------------------------------------------

# Example scenarios. The numbers are illustrative, typical of the dataset's daily pattern.
PRESETS = {
    "Custom values": None,
    "Weekday morning rush": {"day": "Tuesday", "hour": 7, "now": 5900, "lag1": 5000, "lag23": 6100, "lag24": 5800},
    "Weekday evening rush": {"day": "Wednesday", "hour": 16, "now": 6300, "lag1": 5700, "lag23": 5900, "lag24": 6200},
    "Overnight": {"day": "Thursday", "hour": 2, "now": 430, "lag1": 620, "lag23": 390, "lag24": 450},
    "Weekend afternoon": {"day": "Saturday", "hour": 14, "now": 4100, "lag1": 3900, "lag23": 4000, "lag24": 4200},
}

DEFAULTS = {"preset": "Custom values", "day": "Tuesday", "hour": 8, "now": 5200, "lag1": 4700, "lag23": 5400, "lag24": 5100}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(f"in_{key}", value)


def apply_preset() -> None:
    preset = PRESETS[st.session_state["in_preset"]]
    if preset:
        for key, value in preset.items():
            st.session_state[f"in_{key}"] = value


with tab_forecast:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.selectbox(
            "Start from an example",
            list(PRESETS),
            key="in_preset",
            on_change=apply_preset,
            help="Fills the fields below with typical values. You can edit them afterwards.",
        )

        st.subheader("When was the latest reading?")
        c1, c2 = st.columns(2)
        day_name = c1.selectbox("Day of week", WEEKDAYS, key="in_day")
        hour = c2.selectbox("Hour of day", list(range(24)), format_func=lambda h: f"{h:02d}:00", key="in_hour")
        day = WEEKDAYS.index(day_name)

        st.subheader("Vehicles per hour")
        c3, c4 = st.columns(2)
        now = c3.number_input("Latest hour", min_value=0, max_value=10000, step=50, key="in_now")
        lag1 = c4.number_input("1 hour earlier", min_value=0, max_value=10000, step=50, key="in_lag1")
        lag23 = c3.number_input(
            "23 hours earlier",
            min_value=0,
            max_value=10000,
            step=50,
            key="in_lag23",
            help="Same clock hour as the hour being forecast, but the previous day.",
        )
        lag24 = c4.number_input(
            "24 hours earlier",
            min_value=0,
            max_value=10000,
            step=50,
            key="in_lag24",
            help="Same clock hour as the latest reading, but the previous day.",
        )
        st.caption(
            f"With the latest reading at {clock_label(day, hour)}: "
            f"1 hour earlier is {clock_label(day, hour, 1)}, "
            f"23 hours earlier is {clock_label(day, hour, 23)}, "
            f"24 hours earlier is {clock_label(day, hour, 24)}."
        )

        if max(now, lag1, lag23, lag24) > MAX_TRAINING_VOLUME:
            st.warning(
                f"One of the values is higher than anything in the training data "
                f"(maximum {MAX_TRAINING_VOLUME:,}). The forecast may be unreliable."
            )

    row = build_input_row(now, lag1, lag23, lag24, day, hour, FEATURE_ORDER)
    prediction = predict_one(row)
    level, colour = congestion_level(prediction)
    pred_hour, pred_day, _ = next_hour_context(day, hour)

    with right:
        st.subheader(f"Forecast for {WEEKDAYS[pred_day]} {pred_hour:02d}:00")
        st.metric(
            "Predicted vehicles per hour",
            f"{prediction:,.0f}",
            delta=f"{prediction - now:+,.0f} compared with the latest hour",
            delta_color="off",
        )
        st.markdown(
            f"<span style='background:{colour};color:#fff;padding:0.25rem 0.8rem;"
            f"border-radius:999px;font-weight:600'>{level} traffic</span>",
            unsafe_allow_html=True,
        )
        mae = info["mae"]
        st.caption(
            f"On the test data the model was off by about {mae:.0f} vehicles per hour on average, "
            f"so {max(prediction - mae, 0):,.0f} to {prediction + mae:,.0f} is a reasonable rough range."
        )

        chart_df = pd.DataFrame(
            {
                "when": ["24 h earlier", "23 h earlier", "1 h earlier", "Latest hour", "Forecast"],
                "vehicles": [lag24, lag23, lag1, now, prediction],
                "kind": ["Recorded"] * 4 + ["Forecast"],
            }
        )
        chart = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("when:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("vehicles:Q", title="Vehicles per hour"),
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(domain=["Recorded", "Forecast"], range=["#9AA7B5", colour]),
                    legend=None,
                ),
                tooltip=["when", alt.Tooltip("vehicles:Q", format=",.0f")],
            )
            .properties(width="container", height=260)
        )
        st.altair_chart(chart)
        st.caption("The bars are the four readings you entered and the forecast. They are not evenly spaced in time.")

        with st.expander("What the model receives"):
            st.dataframe(row, hide_index=True)
            st.caption(
                "The hour, weekday and weekend flag describe the hour being forecast, "
                "not the hour of the latest reading."
            )


# --------------------------------------------------------------------------
# Tab 2: compare forecasts with real traffic
# --------------------------------------------------------------------------

@st.cache_data(show_spinner="Reading data...")
def cached_history(source) -> pd.Series:
    return load_history(source)


with tab_backtest:
    st.subheader("Compare the forecasts with what really happened")
    st.write(
        "Upload the raw dataset (a CSV with `date_time` and `traffic_volume` columns, such as the "
        "`traffic_volume.csv` saved in your data-collection notebook). The app builds the model "
        "inputs from the data for every hour of the day you pick and plots the forecasts "
        "against the real counts."
    )
    uploaded = st.file_uploader("Dataset CSV", type="csv")
    source = uploaded if uploaded is not None else (DATA_PATH if DATA_PATH.exists() else None)

    if source is None:
        st.info("Upload the CSV to continue. To skip this step in future, save it as `data/traffic_volume.csv`.")
    else:
        try:
            history = cached_history(source)
        except Exception as exc:
            st.error(f"Could not read that file: {exc}")
            st.stop()

        first_day, last_day = history.index.min().date(), history.index.max().date()
        test_times = history.index[history.index >= TEST_START]
        default_day = test_times[len(test_times) // 2].date() if len(test_times) else last_day

        chosen = st.date_input("Day to check", value=default_day, min_value=first_day, max_value=last_day)
        result = backtest_day(model, history, chosen, FEATURE_ORDER)

        if chosen > TEST_START.date():
            st.success("This day is in the held-out test period, so the model never saw it during training.")
        elif chosen == TEST_START.date():
            st.info("The test period starts part-way through this day, so some hours were seen in training.")
        else:
            st.info(
                "This day is in the training period. The model has seen these hours, so the match "
                "will look better than it would on new data. Pick a date after 6 Dec 2017 for a fair check."
            )

        if result.empty:
            st.warning(
                "No hour on this day has all the history the model needs (the sensor data has gaps). "
                "Try another date."
            )
        else:
            scores = score(result["actual"], result["predicted"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Hours scored", len(result))
            m2.metric("Mean absolute error", f"{scores['mae']:.0f}")
            m3.metric("RMSE", f"{scores['rmse']:.0f}")

            long = result.melt(
                id_vars="forecast_for",
                value_vars=["actual", "predicted"],
                var_name="series",
                value_name="vehicles",
            )
            line = (
                alt.Chart(long)
                .mark_line(point=True)
                .encode(
                    x=alt.X("forecast_for:T", title="Hour being forecast", axis=alt.Axis(format="%H:%M")),
                    y=alt.Y("vehicles:Q", title="Vehicles per hour"),
                    color=alt.Color(
                        "series:N",
                        scale=alt.Scale(domain=["actual", "predicted"], range=["#5B6770", "#1D4E89"]),
                        legend=alt.Legend(title=None, orient="top"),
                    ),
                    tooltip=[
                        alt.Tooltip("forecast_for:T", title="Hour", format="%a %H:%M"),
                        "series",
                        alt.Tooltip("vehicles:Q", format=",.0f"),
                    ],
                )
                .properties(width="container", height=320)
            )
            st.altair_chart(line)

            with st.expander("Show the numbers"):
                table = result.assign(
                    actual=result["actual"].round(0),
                    predicted=result["predicted"].round(0),
                    error=(result["predicted"] - result["actual"]).round(0),
                )
                st.dataframe(table, hide_index=True)
