# Intelligent Household Electricity Consumption Forecasting

**A Machine Learning Approach to Short-Term Energy Monitoring and Decision Support**

This project develops a single-household, next-hour electricity consumption forecasting prototype using the UCI Individual Household Electric Power Consumption dataset.

## Project objective

The system aggregates minute-level meter readings into hourly observations and predicts the next hour's household electricity consumption in kWh. It provides historical analytics and model evaluation through a Streamlit application.

The dataset represents one household in Sceaux, France, from December 2006 to November 2010. The application is a historical forecasting demonstration. It does not provide live meter readings, current electricity forecasts, appliance control or predictions for other households.

## Dataset

- Source: UCI Machine Learning Repository, Individual Household Electric Power Consumption, dataset 235.
- Official page: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- Original observations: 2,075,259 minute-level rows and 9 columns.
- The original text file is included in `data/household_power_consumption.txt`.
- Hourly records are retained when at least 54 valid minute readings are available.
- Hourly energy is calculated from mean active power in kW multiplied by one hour.
- Sub-metering energy is calculated by summing minute-level Wh readings and converting to kWh.

## Project structure

```text
household-energy-consumption-prediction/
├── data/
│   └── household_power_consumption.txt
├── notebooks/
│   └── Household_Energy_Consumption_Prediction.ipynb
├── src/
│   ├── preprocessing.py
│   ├── features.py
│   ├── training.py
│   ├── prediction.py
│   └── run_training.py
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── outputs/
│   ├── forecast_dataset.csv
│   ├── validation_model_comparison.csv
│   ├── test_model_comparison.csv
│   ├── test_predictions.csv
│   ├── permutation_feature_importance.csv
│   └── visualisations
├── app/
│   └── streamlit_app.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── README.md
├── LICENSE_DATA.md
└── .gitignore
```

## Run in VS Code on Windows

Open the project root folder in VS Code. Open a terminal in the project root and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Select the `.venv` interpreter in VS Code. For notebook execution, select the `.venv` kernel.

Run the full notebook:

```text
notebooks/Household_Energy_Consumption_Prediction.ipynb
```

The first notebook cell checks whether its required packages are available and installs any missing notebook dependencies. The following cell imports the libraries. Dataset loading checks project-relative and common Colab paths. If the text file is not found, the notebook attempts to download the official UCI archive. A working internet connection is needed for that fallback.

To retrain the saved model from the project root:

```powershell
python -m src.run_training
```

Launch the application:

```powershell
streamlit run app/streamlit_app.py
```

## Run in Google Colab

Upload the notebook and either the project data file or the original ZIP archive to the Colab runtime. Alternatively, upload and extract the complete project ZIP. The notebook checks common `/content` and project-relative paths. If the dataset is not found locally, it attempts to download the official UCI archive.

Run the notebook cells from top to bottom. The notebook contains a separate dependency-check/install cell before the import cell.

## Forecasting methodology

The target is the energy consumption in the next hour. Predictors are constructed only from information available before the target hour.

Features include:
- Hour, weekday, month and day-of-year.
- Weekend indicator and cyclical hour and weekday encodings.
- Previous-hour, previous-day and previous-week energy lags.
- Rolling means over 3, 6 and 24 completed hours.
- Lagged reactive power, voltage, intensity and sub-metering values.

The forecasting frame uses a chronological 70% training, 15% validation and 15% test split. The test period is held out until model selection is complete.

Models compared:
- Seasonal Naive benchmark using the same hour on the previous day.
- Linear Regression.
- Random Forest Regressor.
- HistGradientBoosting Regressor.

The final estimator is selected using validation RMSE. The notebook and reusable source modules save the estimator, metadata, comparisons, test predictions and visualisations.

## Streamlit application

The application uses a separate visual theme from the bike-sharing project and has three tabs:

1. **Forecast studio:** select a historical timestamp and predict its next-hour energy consumption.
2. **Energy patterns:** explore hourly, weekday, monthly and sub-metering patterns.
3. **Model performance:** review test metrics, validation comparison, predictions and feature importance.

The selected timestamp represents a historical forecast target. The recorded value is displayed for retrospective comparison. It is not a live forecast.

## Reproducibility and limitations

The notebook is self-contained and does not import the `src` modules. The source modules provide a reusable training and prediction implementation for the application.

The saved model uses scikit-learn serialization. The requirements file pins the main package versions used for this build. If a model-loading compatibility issue occurs after changing package versions, run `python -m src.run_training` in the active environment to regenerate the model and metadata.

The data covers one household and ends in November 2010. The model should not be interpreted as a general household model or a current 2026 energy forecast. It does not include tariffs, appliance-level labels, live weather or real-time meter data.

## Data citation

UCI Machine Learning Repository. Individual Household Electric Power Consumption. Dataset 235. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
