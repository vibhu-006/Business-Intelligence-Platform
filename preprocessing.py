import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load data
df = pd.read_csv("data\expansion_data.csv")

# Encode city
le = LabelEncoder()
df["city_encoded"] = le.fit_transform(df["city"])

# Feature engineering
df["outlets_per_population"] = df["num_outlets"] / df["population"]
df["competition_to_demand"] = df["competition_density"] / df["demand_index"]

# Define features & target
X = df[
    [
        "city_encoded",
        "population",
        "avg_income",
        "num_outlets",
        "competition_density",
        "avg_order_value",
        "demand_index",
        "outlets_per_population",
        "competition_to_demand"
    ]
]

y = df["annual_profit"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features shape:", X_scaled.shape)
print("Target shape:", y.shape)
