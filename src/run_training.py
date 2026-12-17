from pathlib import Path
from src.preprocessing import load_minute_data, build_hourly_data
from src.features import make_forecasting_frame
from src.training import train_project

ROOT = Path(__file__).resolve().parents[1]
minute = load_minute_data(ROOT / "data" / "household_power_consumption.txt")
hourly = build_hourly_data(minute)
forecast = make_forecasting_frame(hourly)
model, metadata, validation, test_result, _, _ = train_project(
    forecast, ROOT / "outputs", ROOT / "models"
)
print("Selected model:", metadata["selected_model"])
print("Test metrics:", metadata["test_metrics"])
print(validation.to_string(index=False))
