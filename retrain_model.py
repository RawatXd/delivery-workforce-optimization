import sys
sys.path.append(".")

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.forecasting import chronological_split

FEATURES = ["hour", "day_of_week", "is_weekend", "lag_1", "lag_24", "lag_168", "rolling_24_mean"]

df = pd.read_csv("data/processed/demand_features.csv", parse_dates=["order_hour_start"])
train, val, test = chronological_split(df)

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(train[FEATURES], train["orders"])

joblib.dump(rf, "models/random_forest_demand.pkl")
print("Model saved with scikit-learn", __import__("sklearn").__version__)