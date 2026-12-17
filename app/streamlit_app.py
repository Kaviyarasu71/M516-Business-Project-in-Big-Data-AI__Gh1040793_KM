from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
DATA_PATH = ROOT / "data" / "household_power_consumption.txt"
FEATURE_PATH = OUTPUT_DIR / "forecast_dataset.csv"

st.set_page_config(
    page_title="WattWise | Household Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
:root {
    --ink: #17243b;
    --teal: #00b3a4;
    --mint: #b8f3df;
    --gold: #f4bd55;
}
.stApp {
    background: linear-gradient(135deg, #f4f8f7 0%, #edf3f7 58%, #e7f0f1 100%);
    color: var(--ink);
}
[data-testid="stHeader"] { background: rgba(244,248,247,0.92); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17243b 0%, #203b50 100%);
}
[data-testid="stSidebar"] * { color: #f4fbfa !important; }
h1, h2, h3 { color: #17243b; letter-spacing: -0.02em; }
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dce8e6;
    border-radius: 16px;
    padding: 15px 18px;
    box-shadow: 0 5px 18px rgba(23,36,59,0.05);
}
.stButton > button {
    background: #00a99a;
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 650;
}
.stButton > button:hover { background: #008f83; color: white; }
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #008f83;
    border-bottom-color: #00b3a4;
}
.wattwise-banner {
    background: linear-gradient(110deg, #17243b 0%, #24536a 65%, #00a99a 100%);
    padding: 28px 32px;
    border-radius: 20px;
    color: #ffffff;
    margin-bottom: 22px;
}
.wattwise-banner h1 { color: #ffffff; margin: 0; }
.wattwise-banner p { color: #d8f4ef; margin: 8px 0 0 0; }
.small-note {
    background: #fff8e8;
    border-left: 4px solid #f4bd55;
    padding: 12px 15px;
    border-radius: 8px;
    color: #4d432d;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_forecast_data():
    frame = pd.read_csv(FEATURE_PATH, parse_dates=["timestamp"])
    frame = frame.set_index("timestamp").sort_index()
    return frame

@st.cache_data
def load_test_predictions():
    return pd.read_csv(OUTPUT_DIR / "test_predictions.csv", parse_dates=["timestamp"])

def train_fallback():
    from src.preprocessing import load_minute_data, build_hourly_data
    from src.features import make_forecasting_frame
    from src.training import train_project
    minute = load_minute_data(DATA_PATH)
    hourly = build_hourly_data(minute)
    forecast = make_forecasting_frame(hourly)
    train_project(forecast, OUTPUT_DIR, MODEL_DIR)
    st.cache_data.clear()

@st.cache_resource
def load_model_bundle():
    model_path = MODEL_DIR / "best_model.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"
    try:
        from joblib import load
        model = load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return model, metadata
    except Exception:
        train_fallback()
        from joblib import load
        model = load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return model, metadata

try:
    forecast_data = load_forecast_data()
    model, metadata = load_model_bundle()
except Exception as exc:
    st.error("The forecasting files could not be loaded. Run `python -m src.run_training` from the project root, then restart the application.")
    st.exception(exc)
    st.stop()

st.markdown("""
<div class="wattwise-banner">
    <h1>⚡ WattWise</h1>
    <p>Household Energy Intelligence · Historical next-hour electricity forecasting</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## WATTWISE")
    st.caption("HOUSEHOLD ENERGY LAB")
    st.markdown("---")
    st.markdown("**Forecast configuration**")
    st.write("Forecast horizon: **1 hour**")
    st.write("Measurement: **kWh**")
    st.write("Dataset: **Single household**")
    st.markdown("---")
    st.caption("Historical demonstration using UCI household electricity readings from 2006–2010.")

forecast_tab, analytics_tab, evaluation_tab = st.tabs([
    "⚡ Forecast studio",
    "◫ Energy patterns",
    "◎ Model performance"
])

with forecast_tab:
    st.subheader("Next-hour consumption forecast")
    st.write("Choose a historical forecast timestamp. The model uses measurements available before the selected hour to estimate energy consumption during that hour.")
    available_dates = sorted(pd.Index(forecast_data.index.date).unique())
    default_date = available_dates[len(available_dates) // 2]
    chosen_date = st.date_input(
        "Forecast date",
        value=default_date,
        min_value=available_dates[0],
        max_value=available_dates[-1]
    )
    day_rows = forecast_data.loc[forecast_data.index.date == chosen_date]
    if day_rows.empty:
        st.warning("No valid forecast observations are available for this date. Select another date.")
    else:
        chosen_hour = st.selectbox(
            "Forecast hour",
            options=[int(ts.hour) for ts in day_rows.index],
            format_func=lambda value: f"{value:02d}:00 to {(value + 1) % 24:02d}:00"
        )
        selected_timestamp = day_rows.index[day_rows.index.hour == chosen_hour][0]
        feature_names = metadata["features"]
        input_row = forecast_data.loc[[selected_timestamp], feature_names]
        prediction = max(0.0, float(model.predict(input_row)[0]))
        actual = float(forecast_data.loc[selected_timestamp, "target_kwh"])
        previous = float(forecast_data.loc[selected_timestamp, "energy_lag_1"])
        delta = prediction - previous
        st.markdown("---")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Predicted consumption", f"{prediction:.3f} kWh")
        metric_columns[1].metric("Recorded consumption", f"{actual:.3f} kWh")
        metric_columns[2].metric("Change from previous hour", f"{delta:+.3f} kWh")
        st.markdown(
            f"<div class='small-note'>Historical forecast timestamp: <b>{selected_timestamp:%d %B %Y, %H:%M}</b>. "
            "The recorded value is shown only for retrospective evaluation.</div>",
            unsafe_allow_html=True
        )
        recent = forecast_data.loc[:selected_timestamp, "target_kwh"].tail(48)
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.plot(recent.index, recent.values, linewidth=2, color="#168f91", label="Recorded consumption")
        ax.scatter([selected_timestamp], [prediction], color="#e7a93e", s=90, zorder=4, label="Forecast")
        ax.set_ylabel("Energy (kWh)")
        ax.set_title("Recent household consumption and selected forecast")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        with st.expander("View model input features"):
            st.dataframe(input_row.T.rename(columns={selected_timestamp: "Input value"}), use_container_width=True)

with analytics_tab:
    st.subheader("Household energy patterns")
    st.write("Explore the historical electricity profile and the contribution of the household sub-metering categories.")
    analysis = forecast_data.copy()
    analysis["hour"] = analysis.index.hour
    analysis["weekday"] = analysis.index.day_name()
    analysis["month"] = analysis.index.month
    c1, c2 = st.columns(2)
    with c1:
        by_hour = analysis.groupby("hour")["target_kwh"].mean()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(by_hour.index, by_hour.values, marker="o", color="#168f91", linewidth=2)
        ax.set_title("Average consumption by hour")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Average kWh")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with c2:
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_weekday = analysis.groupby("weekday")["target_kwh"].mean().reindex(order)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(by_weekday.index, by_weekday.values, color="#e7a93e")
        ax.set_title("Average consumption by weekday")
        ax.set_ylabel("Average kWh")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    by_month = analysis.groupby("month")["target_kwh"].mean()
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(by_month.index, by_month.values, marker="o", color="#4b7193", linewidth=2)
    ax.set_title("Average consumption by month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average kWh")
    ax.set_xticks(range(1, 13))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    submeter_features = [
        "sub_metering_1_kwh_lag_1",
        "sub_metering_2_kwh_lag_1",
        "sub_metering_3_kwh_lag_1"
    ]
    submeter_values = analysis[submeter_features].mean()
    submeter_labels = ["Kitchen", "Laundry", "Water heating / AC"]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.barh(submeter_labels, submeter_values.values, color=["#168f91", "#4b7193", "#e7a93e"])
    ax.set_title("Average previous-hour sub-metering")
    ax.set_xlabel("Energy (kWh)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Sub-metering values are historical measurements from the preceding hour. They are not appliance-level forecasts.")

with evaluation_tab:
    st.subheader("Model performance")
    metrics = metadata["test_metrics"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Mean Absolute Error", f"{metrics['MAE']:.3f} kWh")
    k2.metric("Root Mean Squared Error", f"{metrics['RMSE']:.3f} kWh")
    k3.metric("R-squared", f"{metrics['R2']:.3f}")
    st.write(f"Selected model: **{metadata['selected_model']}**")
    st.caption(f"Test observations: {metadata['test_rows']:,}")
    comparison_path = OUTPUT_DIR / "validation_model_comparison.csv"
    if comparison_path.exists():
        st.markdown("#### Validation model comparison")
        st.dataframe(pd.read_csv(comparison_path).round(4), use_container_width=True, hide_index=True)
    predictions = load_test_predictions()
    view = predictions.head(400)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(view["timestamp"], view["actual_kwh"], label="Actual", color="#17243b", linewidth=1.2)
    ax.plot(view["timestamp"], view["predicted_kwh"], label="Predicted", color="#00a99a", linewidth=1.2)
    ax.set_title("Actual and predicted test consumption")
    ax.set_ylabel("Energy (kWh)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    importance_path = OUTPUT_DIR / "permutation_feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path).head(10).sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(importance["feature"], importance["importance_mean"], color="#168f91")
        ax.set_title("Permutation feature importance")
        ax.set_xlabel("Mean importance")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.markdown("---")
st.caption("WattWise is a historical forecasting prototype based on one household dataset. It does not provide live meter readings, current electricity forecasts or appliance control.")
