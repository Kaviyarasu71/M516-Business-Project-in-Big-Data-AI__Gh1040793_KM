from pathlib import Path
import pandas as pd
import numpy as np

COLUMNS = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
]

def load_minute_data(path):
    frame = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    frame["timestamp"] = pd.to_datetime(
        frame["Date"] + " " + frame["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )
    for column in COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return frame[COLUMNS]

def build_hourly_data(frame, minimum_coverage=54):
    grouped = frame.resample("h")
    hourly = grouped[COLUMNS].mean()
    coverage = grouped["Global_active_power"].count().rename("valid_minutes")
    submeter_energy = grouped[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum() / 1000
    hourly["energy_kwh"] = hourly["Global_active_power"]
    hourly["sub_metering_1_kwh"] = submeter_energy["Sub_metering_1"]
    hourly["sub_metering_2_kwh"] = submeter_energy["Sub_metering_2"]
    hourly["sub_metering_3_kwh"] = submeter_energy["Sub_metering_3"]
    hourly["valid_minutes"] = coverage
    hourly = hourly.loc[hourly["valid_minutes"] >= minimum_coverage]
    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    return hourly.reindex(full_index).rename_axis("timestamp")
