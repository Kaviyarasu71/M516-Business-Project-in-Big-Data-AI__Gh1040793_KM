from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from .features import get_feature_columns

def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred)
    }

def train_project(forecast_frame, output_dir, model_dir):
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    features = get_feature_columns(forecast_frame)
    X = forecast_frame[features]
    y = forecast_frame["target_kwh"]
    n = len(forecast_frame)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:validation_end], y.iloc[train_end:validation_end]
    X_test, y_test = X.iloc[validation_end:], y.iloc[validation_end:]
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=35, min_samples_leaf=2, max_features=0.9,
            random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=60, learning_rate=0.07, max_leaf_nodes=25,
            l2_regularization=0.1, random_state=42
        )
    }
    validation_rows = []
    fitted = {}
    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        fitted[name] = estimator
        pred = estimator.predict(X_val)
        validation_rows.append({"Model": name, **regression_metrics(y_val, pred)})
    seasonal_val = X_val["energy_lag_24"].to_numpy()
    validation_rows.append({"Model": "Seasonal Naive (24h)", **regression_metrics(y_val, seasonal_val)})
    validation = pd.DataFrame(validation_rows).sort_values("RMSE")
    validation.to_csv(output_dir / "validation_model_comparison.csv", index=False)
    selected_name = validation.loc[validation["Model"].isin(models), "RMSE"].idxmin()
    selected_name = validation.loc[selected_name, "Model"]
    final_model = models[selected_name]
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    final_model.fit(X_train_val, y_train_val)
    test_pred = final_model.predict(X_test)
    test_metrics = regression_metrics(y_test, test_pred)
    test_result = pd.DataFrame({
        "timestamp": forecast_frame.index[validation_end:],
        "actual_kwh": y_test.to_numpy(),
        "predicted_kwh": test_pred,
        "seasonal_naive_kwh": X_test["energy_lag_24"].to_numpy()
    })
    test_result.to_csv(output_dir / "test_predictions.csv", index=False)
    test_comparison = pd.DataFrame([
        {"Model": selected_name, **test_metrics},
        {"Model": "Seasonal Naive (24h)", **regression_metrics(y_test, X_test["energy_lag_24"].to_numpy())}
    ])
    test_comparison.to_csv(output_dir / "test_model_comparison.csv", index=False)
    importance_sample = X_test.sample(n=min(120, len(X_test)), random_state=42)
    importance_target = y_test.loc[importance_sample.index]
    importance = permutation_importance(
        final_model, importance_sample, importance_target,
        n_repeats=1, random_state=42, scoring="neg_mean_squared_error", n_jobs=1
    )
    importance_table = pd.DataFrame({
        "feature": features,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values("importance_mean", ascending=False)
    importance_table.to_csv(output_dir / "permutation_feature_importance.csv", index=False)
    dump(final_model, model_dir / "best_model.joblib")
    metadata = {
        "selected_model": selected_name,
        "features": features,
        "test_metrics": test_metrics,
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "target": "Next-hour household electricity consumption (kWh)",
        "forecast_horizon": "1 hour"
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    forecast_frame.to_csv(output_dir / "forecast_dataset.csv", index_label="timestamp")
    return final_model, metadata, validation, test_result, X_test, y_test
