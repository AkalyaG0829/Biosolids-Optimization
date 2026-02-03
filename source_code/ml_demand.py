import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def build_training_frame(n_demand, farms, planting, weather):
    # Melt demand to long format: date, farm_id, demand_kgN
    demand_long = n_demand.melt(id_vars=["date"], var_name="farm_id", value_name="demand_kgN")
    demand_long["date"] = pd.to_datetime(demand_long["date"])

    # Merge farm attributes
    df = demand_long.merge(farms[["farm_id","zone","area_ha","lat","lon"]], on="farm_id", how="left")

    # Merge planting schedule (choose active crop by date)
    planting_sorted = planting.sort_values(["farm_id","plant_date"])
    df = df.merge(planting_sorted, on="farm_id", how="left")

    # Active crop flag
    df["active"] = (df["date"] >= df["plant_date"]) & (df["date"] <= df["harvest_date"])
    df["crop_type"] = df["crop"].where(df["active"], "None")

    # Add rainfall by zone
    df = df.merge(weather, on="date", how="left")
    df["rain_mm"] = df.apply(lambda r: r[r["zone"]], axis=1)

    # Days since planting
    df["days_since_planting"] = (df["date"] - df["plant_date"]).dt.days.clip(lower=0).fillna(0)

    # Clean
    df = df.dropna(subset=["demand_kgN"])
    return df[["farm_id","date","demand_kgN","crop_type","days_since_planting","zone","rain_mm","area_ha"]]


def train_model(df):
    # One-hot encode features
    X = pd.get_dummies(df[["crop_type","days_since_planting","zone","rain_mm","area_ha"]], drop_first=True)
    y = df["demand_kgN"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Save training feature names for later alignment
    model.feature_names_in_ = X.columns

    return model, {"rmse": rmse, "r2": r2}


def predict_daily_demand(model, farms, planting, weather, date):
    # Build features for all farms on a given date
    rows = []
    for _, f in farms.iterrows():
        farm_id = f["farm_id"]
        zone = f["zone"]
        rain_mm = weather.loc[weather["date"] == date, zone].values[0]

        # Active crop
        ps = planting[planting["farm_id"] == farm_id]
        ps = ps[(ps["plant_date"] <= date) & (ps["harvest_date"] >= date)]
        crop_type = ps["crop"].iloc[0] if not ps.empty else "None"
        days_since = (date - ps["plant_date"].iloc[0]).days if not ps.empty else 0

        rows.append({
            "farm_id": farm_id,
            "crop_type": crop_type,
            "days_since_planting": days_since,
            "zone": zone,
            "rain_mm": rain_mm,
            "area_ha": f["area_ha"]
        })

    feat = pd.DataFrame(rows)

    # One-hot encode features
    X = pd.get_dummies(feat[["crop_type","days_since_planting","zone","rain_mm","area_ha"]], drop_first=True)

    # Align prediction features with training features
    X = X.reindex(columns=model.feature_names_in_, fill_value=0)

    preds = model.predict(X)
    return pd.Series(preds, index=feat["farm_id"])