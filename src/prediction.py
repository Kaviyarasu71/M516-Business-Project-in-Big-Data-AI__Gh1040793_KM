from pathlib import Path
import json
import pandas as pd
from joblib import load

def load_saved_model(model_dir):
    model_dir = Path(model_dir)
    model = load(model_dir / "best_model.joblib")
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    return model, metadata

def predict_selected_timestamp(model, metadata, forecast_frame, timestamp):
    row = forecast_frame.loc[pd.Timestamp(timestamp), metadata["features"]]
    prediction = float(model.predict(row.to_frame().T)[0])
    return max(0.0, prediction)
