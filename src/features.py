import numpy as np
import pandas as pd

TARGET = "energy_kwh"

def make_forecasting_frame(hourly):
    frame = hourly.copy()
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    y = frame[TARGET].rename("target_kwh")
    X = pd.DataFrame(index=frame.index)
    X["hour"] = X.index.hour
    X["day_of_week"] = X.index.dayofweek
    X["month"] = X.index.month
    X["day_of_year"] = X.index.dayofyear
    X["is_weekend"] = (X.index.dayofweek >= 5).astype(int)
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
    X["weekday_sin"] = np.sin(2 * np.pi * X["day_of_week"] / 7)
    X["weekday_cos"] = np.cos(2 * np.pi * X["day_of_week"] / 7)
    for lag in [1, 2, 3, 24, 168]:
        X[f"energy_lag_{lag}"] = y.shift(lag)
    for window in [3, 6, 24]:
        X[f"energy_rolling_mean_{window}"] = y.shift(1).rolling(window, min_periods=window).mean()
    for column in [
        "Global_reactive_power", "Voltage", "Global_intensity",
        "sub_metering_1_kwh", "sub_metering_2_kwh", "sub_metering_3_kwh"
    ]:
        X[f"{column}_lag_1"] = frame[column].shift(1)
    result = X.join(y)
    result = result.replace([np.inf, -np.inf], np.nan).dropna()
    return result

def get_feature_columns(frame):
    return [column for column in frame.columns if column != "target_kwh"]
