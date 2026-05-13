import pandas as pd
import numpy as np
from datetime import datetime
from classify_helper import get_imbalance_data, get_historical_weather, get_weather_forecast
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ===================================================================
# 1. DATE SETUP
# ===================================================================

date_to_be_classified = str(datetime.now() + pd.DateOffset(1))[:10]
last_datetime = (
    pd.to_datetime(date_to_be_classified) + pd.DateOffset(days=1, hours=-1)
)

print("Current date:", datetime.now())
print("Predicting:", date_to_be_classified)

# ===================================================================
# 2. LOAD IMBALANCE DATA (target variable)
# ===================================================================

imbalance_data = get_imbalance_data()

# ===================================================================
# 3. LOAD WEATHER DATA
# ===================================================================

start_date = "2024-01-01"

city_coordinates = [
    [41.0082, 28.9784],   # Istanbul
    [39.9334, 32.8597],   # Ankara
    [38.4192, 27.1287],   # Izmir
    [37.8746, 32.4932],   # Konya
]

weather_variables = [
    "temperature_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover",
]

weather_models = ["ecmwf_ifs025"]

try:
    print("Fetching historical weather ...")
    meteo_hist = get_historical_weather(
        start_date=start_date,
        variables=weather_variables,
        coordinates=city_coordinates,
        get_forecast_data=True,
    )

    print("Fetching weather forecast ...")
    meteo_future = get_weather_forecast(
        forecast_days=5,
        past_days=30,
        variables=weather_variables,
        coordinates=city_coordinates,
        models=weather_models,
    )

    meteo_hist = meteo_hist.dropna()
    meteo_future = meteo_future.dropna()

    meteo_hist.insert(0, "type", "historical")
    meteo_future.insert(0, "type", "future")

    meteo_all = pd.concat([meteo_hist, meteo_future], axis=0)
    meteo_all["priority"] = meteo_all.groupby("dt")["type"].rank(ascending=False)
    meteo_all = meteo_all[meteo_all["priority"] == 1].sort_values("dt")
    meteo_all = meteo_all.drop(["type", "priority"], axis=1)
    weather_available = True
    print("Weather data loaded successfully.")
except Exception as e:
    print(f"Weather fetch failed ({e}), proceeding without weather features.")
    weather_available = False

# ===================================================================
# 4. BUILD MAIN TABLE
# ===================================================================

df_dates = pd.date_range(start_date, last_datetime, freq="1h")
df_dates = df_dates.tz_localize("Europe/Istanbul")
df = pd.DataFrame({"dt": df_dates})

imb_cols = ["dt", "net", "system_direction",
            "upRegulationDelivered", "downRegulationDelivered"]
imbalance_subset = imbalance_data[imb_cols].copy()
imbalance_subset["dt"] = pd.to_datetime(imbalance_subset["dt"]).dt.tz_localize("Europe/Istanbul")
df = df.merge(imbalance_subset, on="dt", how="left")

if weather_available:
    df = df.merge(meteo_all, on="dt", how="left")

# ===================================================================
# 5. FEATURE ENGINEERING
# ===================================================================

# ---- Calendar ---------------------------------------------------
df["hour"] = df["dt"].dt.hour
df["day_of_week"] = df["dt"].dt.dayofweek
df["month"] = df["dt"].dt.month
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["day_sin"] = np.sin(2 * np.pi * df["dt"].dt.dayofyear / 365)
df["day_cos"] = np.cos(2 * np.pi * df["dt"].dt.dayofyear / 365)
df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# Peak hour indicators
df["is_peak"] = ((df["hour"] >= 8) & (df["hour"] <= 20)).astype(int)
df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

# ---- Lag features (net imbalance) - extended --------------------
for lag in [1, 2, 3, 24, 25, 47, 48, 49, 72, 96, 120, 144, 168, 336]:
    df[f"net_lag_{lag}"] = df["net"].shift(lag)

# ---- Regulation lag features (multiple horizons) ----------------
for lag in [24, 48, 72, 168]:
    df[f"upreg_lag_{lag}"] = df["upRegulationDelivered"].shift(lag)
    df[f"downreg_lag_{lag}"] = df["downRegulationDelivered"].shift(lag)

# Regulation ratios
for lag in [24, 48]:
    upreg_s = df["upRegulationDelivered"].shift(lag)
    downreg_s = df["downRegulationDelivered"].shift(lag)
    total_reg = upreg_s + downreg_s
    df[f"reg_ratio_{lag}"] = np.where(total_reg > 0, upreg_s / total_reg, 0.5)
    df[f"net_reg_diff_{lag}"] = upreg_s - downreg_s

# ---- Rolling statistics (shifted by 48h) ------------------------
for w in [6, 12, 24, 48, 72, 168]:
    df[f"net_rmean_{w}"] = (
        df["net"].shift(48).rolling(w, min_periods=1).mean()
    )
for w in [12, 24, 48, 168]:
    df[f"net_rstd_{w}"] = (
        df["net"].shift(48).rolling(w, min_periods=1).std()
    )
for w in [24, 48, 168]:
    df[f"net_rmedian_{w}"] = (
        df["net"].shift(48).rolling(w, min_periods=1).median()
    )
    df[f"net_rmin_{w}"] = (
        df["net"].shift(48).rolling(w, min_periods=1).min()
    )
    df[f"net_rmax_{w}"] = (
        df["net"].shift(48).rolling(w, min_periods=1).max()
    )

# Rolling regulation stats
for w in [24, 48, 168]:
    df[f"upreg_rmean_{w}"] = (
        df["upRegulationDelivered"].shift(48).rolling(w, min_periods=1).mean()
    )
    df[f"downreg_rmean_{w}"] = (
        df["downRegulationDelivered"].shift(48).rolling(w, min_periods=1).mean()
    )

# ---- EWM features -----------------------------------------------
for span in [24, 48, 168]:
    df[f"net_ewm_{span}"] = (
        df["net"].shift(48).ewm(span=span, min_periods=1).mean()
    )

# ---- Trend features ---------------------------------------------
df["net_trend_week"] = df["net_lag_168"] - df["net_lag_336"]
df["net_trend_day"] = df["net_lag_48"] - df["net_lag_72"]
df["net_trend_2day"] = df["net_lag_48"] - df["net_lag_96"]
df["rmean_trend"] = df["net_rmean_24"] - df["net_rmean_168"]

# ---- Absolute net (magnitude) features --------------------------
df["abs_net_lag_24"] = df["net"].shift(24).abs()
df["abs_net_lag_48"] = df["net"].shift(48).abs()
df["abs_net_rmean_24"] = (
    df["net"].shift(48).abs().rolling(24, min_periods=1).mean()
)

# ---- Direction encoding at lags ---------------------------------
dir_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
for lag in [24, 48, 72, 168]:
    df[f"dir_lag_{lag}"] = df["system_direction"].map(dir_map).shift(lag)

# Same-hour direction from past days
for d in [1, 2, 3, 7]:
    df[f"dir_lag_{d*24}h"] = df["system_direction"].map(dir_map).shift(d * 24)

# ---- Direction frequency (shifted by 48h) -----------------------
for label in ["Positive", "Negative", "Neutral"]:
    for window in [48, 168, 336]:
        df[f"freq_{label.lower()}_{window}h"] = (
            (df["system_direction"] == label)
            .astype(float)
            .shift(48)
            .rolling(window, min_periods=24)
            .mean()
        )

# ---- Direction transition features ------------------------------
dir_numeric = df["system_direction"].map(dir_map)
df["dir_change_48"] = (
    (dir_numeric.shift(48) != dir_numeric.shift(49)).astype(float)
)
df["dir_changes_24h"] = (
    (dir_numeric.shift(48) != dir_numeric.shift(49))
    .astype(float)
    .rolling(24, min_periods=1)
    .sum()
)
df["dir_changes_168h"] = (
    (dir_numeric.shift(48) != dir_numeric.shift(49))
    .astype(float)
    .rolling(168, min_periods=1)
    .sum()
)

# ---- Hour-specific features ------------------------------------
df["net_hour_avg_7d"] = (
    df.groupby("hour")["net"]
    .transform(lambda x: x.shift(48).rolling(7, min_periods=1).mean())
)
df["net_hour_std_7d"] = (
    df.groupby("hour")["net"]
    .transform(lambda x: x.shift(48).rolling(7, min_periods=1).std())
)

# ---- Volatility ------------------------------------------------
df["net_volatility_24"] = df["net_rstd_24"] / (df["net_rmean_24"].abs() + 1)

# ===================================================================
# 6. DEFINE FEATURES AND TRAIN
# ===================================================================

weather_cols = sorted([c for c in df.columns if c.startswith("location_")])

feature_cols = [
    # Calendar
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "day_sin", "day_cos", "dow_sin", "dow_cos",
    "is_peak", "is_night",
    # Net lags
    "net_lag_1", "net_lag_2", "net_lag_3",
    "net_lag_24", "net_lag_25", "net_lag_47", "net_lag_48", "net_lag_49",
    "net_lag_72", "net_lag_96", "net_lag_120", "net_lag_144",
    "net_lag_168", "net_lag_336",
    # Regulation lags
    "upreg_lag_24", "downreg_lag_24",
    "upreg_lag_48", "downreg_lag_48",
    "upreg_lag_72", "downreg_lag_72",
    "upreg_lag_168", "downreg_lag_168",
    # Regulation ratios
    "reg_ratio_24", "reg_ratio_48",
    "net_reg_diff_24", "net_reg_diff_48",
    # Rolling stats
    "net_rmean_6", "net_rmean_12", "net_rmean_24", "net_rmean_48",
    "net_rmean_72", "net_rmean_168",
    "net_rstd_12", "net_rstd_24", "net_rstd_48", "net_rstd_168",
    "net_rmedian_24", "net_rmedian_48", "net_rmedian_168",
    "net_rmin_24", "net_rmin_48", "net_rmin_168",
    "net_rmax_24", "net_rmax_48", "net_rmax_168",
    # Rolling regulation
    "upreg_rmean_24", "upreg_rmean_48", "upreg_rmean_168",
    "downreg_rmean_24", "downreg_rmean_48", "downreg_rmean_168",
    # EWM
    "net_ewm_24", "net_ewm_48", "net_ewm_168",
    # Trends
    "net_trend_week", "net_trend_day", "net_trend_2day", "rmean_trend",
    # Absolute net
    "abs_net_lag_24", "abs_net_lag_48", "abs_net_rmean_24",
    # Direction lags
    "dir_lag_24", "dir_lag_48", "dir_lag_72", "dir_lag_168",
    "dir_lag_24h", "dir_lag_48h", "dir_lag_72h", "dir_lag_168h",
    # Direction frequency
    "freq_positive_48h", "freq_negative_48h", "freq_neutral_48h",
    "freq_positive_168h", "freq_negative_168h", "freq_neutral_168h",
    "freq_positive_336h", "freq_negative_336h", "freq_neutral_336h",
    # Direction transitions
    "dir_change_48", "dir_changes_24h", "dir_changes_168h",
    # Hour-specific
    "net_hour_avg_7d", "net_hour_std_7d",
    # Volatility
    "net_volatility_24",
] + weather_cols

train_mask = df["system_direction"].notna()
train_X = df.loc[train_mask, feature_cols]
train_y = df.loc[train_mask, "system_direction"]

print(f"Features: {len(feature_cols)}")
print(f"Training samples: {len(train_X)}")

# ---- Build ensemble model (inspired by paper s44196-024-00464-1) ----
estimators = []

hgb = HistGradientBoostingClassifier(
    max_iter=1200,
    max_depth=6,
    learning_rate=0.02,
    min_samples_leaf=30,
    l2_regularization=2.0,
    max_bins=255,
    class_weight="balanced",
    random_state=42,
)
estimators.append(("hgb", hgb))

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
estimators.append(("rf", rf))

if HAS_LGBM:
    lgbm = LGBMClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.02,
        min_child_samples=30,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )
    estimators.append(("lgbm", lgbm))

if HAS_XGB:
    xgb = XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.02,
        min_child_weight=30,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    estimators.append(("xgb", xgb))

model = VotingClassifier(
    estimators=estimators,
    voting="soft",
    n_jobs=-1,
)

print(f"Ensemble with {len(estimators)} models: {[e[0] for e in estimators]}")
model.fit(train_X, train_y)

# ===================================================================
# 7. PREDICT NEXT DAY
# ===================================================================

next_day_X = df.iloc[-24:][feature_cols]
predictions = model.predict(next_day_X).tolist()

valid_labels = {"Positive", "Negative", "Neutral"}
predictions = [p if p in valid_labels else "Neutral" for p in predictions]

print(predictions)
