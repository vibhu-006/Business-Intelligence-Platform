import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/expansion_data.csv")

# -----------------------------
# Encode city
# -----------------------------
le = LabelEncoder()
df["city_encoded"] = le.fit_transform(df["city"])

# -----------------------------
# Feature engineering
# -----------------------------
df["competition_to_demand"] = (
    df["competition_density"] / df["demand_index"]
)

FEATURES = [
    "city_encoded",
    "population",
    "avg_income",
    "num_outlets",
    "competition_density",
    "avg_order_value",
    "demand_index",
    "competition_to_demand"
]

TARGET = "annual_profit"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# Train / Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Random Forest model
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

rf.fit(X_train, y_train)

# -----------------------------
# Evaluate model
# -----------------------------
preds = rf.predict(X_test)

print("\nPROFIT PREDICTION MODEL RESULTS")
print("--------------------------------")
print("R2 Score :", round(r2_score(y_test, preds), 3))
print("MAE      :", int(mean_absolute_error(y_test, preds)))

# -----------------------------
# Save model & encoder
# -----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(rf, "models/profit_model.pkl")
joblib.dump(le, "models/city_encoder.pkl")

print("\nModel saved to models/profit_model.pkl")
print("City encoder saved to models/city_encoder.pkl")
