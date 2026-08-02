import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
import joblib
import os

# -----------------------------
# Load real-world dataset
# -----------------------------
df = pd.read_csv("data/expansion_data_real_competition.csv")

# -----------------------------
# Encode city
# -----------------------------
le = LabelEncoder()
df["city_encoded"] = le.fit_transform(df["city"])

# -----------------------------
# Feature engineering
# -----------------------------
df["competition_to_population"] = (
    df["competition_density"] / (df["population"] / 1_000_000)
)

FEATURES = [
    "city_encoded",
    "population",
    "avg_income",
    "competition_density",
    "competition_to_population",
    "avg_order_value",
    "demand_index"
]

TARGET = "annual_profit"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# Train / test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Random Forest
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
preds = rf.predict(X_test)

r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)

print("📊 MODEL PERFORMANCE (REAL DATA)")
print("--------------------------------")
print("R² Score:", round(r2, 3))
print("MAE     :", int(mae))

# -----------------------------
# Feature importance (permutation)
# -----------------------------
perm = permutation_importance(
    rf, X_test, y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

fi_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": perm.importances_mean
}).sort_values(by="importance", ascending=False)

# -----------------------------
# Save artifacts
# -----------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("data/model_outputs", exist_ok=True)

joblib.dump(rf, "models/profit_model_real.pkl")
joblib.dump(le, "models/city_encoder_real.pkl")

fi_df.to_csv(
    "data/model_outputs/feature_importance_real.csv",
    index=False
)

print("\n✅ Model and explainability artifacts saved")
print(fi_df)
