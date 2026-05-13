# Energy Market Imbalance Direction Classifier

> **Machine Learning / Time Series** | Python + scikit-learn + XGBoost + LightGBM

Predicts the **direction of energy imbalance** (positive/negative) in the Turkish electricity market for the next day, using historical imbalance data and weather forecasts. Used for energy trading decision support.

## Problem

In electricity markets, the imbalance price penalizes deviations between scheduled and actual generation/consumption. Predicting the imbalance direction allows energy traders to optimize their bidding strategy and reduce penalty costs.

## Approach

### Data Sources
- **EPIAS Transparency Platform**: Historical hourly energy imbalance data (MWh)
- **Open-Meteo API**: Weather forecasts (temperature, wind, solar radiation, cloud cover)

### Feature Engineering
- Lagged imbalance values (1h, 24h, 168h)
- Rolling statistics (mean, std, min, max over 24h/168h windows)
- Calendar features (hour, day-of-week, month, holiday flags)
- Weather forecast variables (temperature, wind speed, solar irradiance)
- Cross-features (weather × calendar interactions)

### Models
- **HistGradientBoosting** (scikit-learn) — primary model
- **Random Forest** — ensemble diversity
- **XGBoost / LightGBM** — gradient boosting variants
- **Voting Classifier** — soft-vote ensemble of all models

### Pipeline
1. Fetch imbalance data from EPIAS API
2. Fetch weather forecasts from Open-Meteo
3. Engineer features with proper temporal alignment (no look-ahead bias)
4. Train ensemble classifier on historical data
5. Predict next-day hourly imbalance direction

## Project Structure

```
├── classify.py           # Main pipeline: data fetch → feature engineering → train → predict
├── classify_helper.py    # API clients (EPIAS + Open-Meteo) + feature engineering
└── requirements.txt      # Pinned dependencies
```

## Usage

```bash
pip install -r requirements.txt
python classify.py
# Outputs: hourly imbalance direction predictions for tomorrow
```

## Requirements

```
pandas, numpy, scikit-learn, requests
xgboost (optional), lightgbm (optional)
```

## Academic Context

Built for IE 48B (Special Topics in Time Series Analytics) at Bogazici University — a real-world classification challenge on live energy market data.
