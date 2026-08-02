import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

print("🔥 RUNNING UPDATED RECOMMENDATION ENGINE 🔥")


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
df["competition_to_demand"] = df["competition_density"] / df["demand_index"]

features = [
    "city_encoded",
    "population",
    "avg_income",
    "num_outlets",
    "competition_density",
    "avg_order_value",
    "demand_index",
    "competition_to_demand"
]

X = df[features]
y = df["annual_profit"]

# -----------------------------
# Train profit model (RF)
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
rf.fit(X, y)

# -----------------------------
# Load saturation data
# -----------------------------
#from saturation_model import saturation_df
saturation_df = pd.read_csv("data\saturation_results.csv")


# -----------------------------
# Recommendation logic
# -----------------------------
SETUP_COST = 3_000_000  # 30 Lakhs

recommendations = []

for city in saturation_df["city"]:
    city_data = df[df["city"] == city].iloc[0]



    city_encoded = le.transform([city])[0]

    input_row = pd.DataFrame([{
        "city_encoded": city_encoded,
        "population": city_data["population"],
        "avg_income": city_data["avg_income"],
        "num_outlets": int(city_data["num_outlets"]) + 1,

        "competition_density": city_data["competition_density"],
        "avg_order_value": city_data["avg_order_value"],
        "demand_index": city_data["demand_index"],
        "competition_to_demand": city_data["competition_to_demand"]

    }])
    print(
    city,
    "current outlets:",
    int(city_data["num_outlets"]),
    "simulated:",
    int(city_data["num_outlets"]) + 1
)


    predicted_profit = rf.predict(input_row)[0]

    saturation_status = saturation_df[
        saturation_df["city"] == city
    ]["saturation_status"].values[0]

    optimal_outlets = saturation_df[
        saturation_df["city"] == city
    ]["optimal_outlets"].values[0]

    # Risk penalty
    if saturation_status == "High":
        risk_penalty = 0.5
    elif saturation_status == "Medium":
        risk_penalty = 0.3
    else:
        risk_penalty = 0.1

    roi_score = predicted_profit / SETUP_COST

    final_score = (roi_score * 0.8) - (risk_penalty * 0.4)


    recommendations.append({
        "city": city,
        "predicted_profit": int(predicted_profit),
        "optimal_outlets": int(optimal_outlets),
        "saturation_status": saturation_status,
        "final_score": round(final_score, 3)
    })

recommendation_df = pd.DataFrame(recommendations)
recommendation_df = recommendation_df.sort_values(
    by="final_score", ascending=False
)

print("\nFINAL EXPANSION RECOMMENDATIONS\n")
print(recommendation_df)
