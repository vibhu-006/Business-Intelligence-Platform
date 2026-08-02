import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# Load competition proxy
# -----------------------------
df = pd.read_csv("data/city_competition_proxy.csv")

# -----------------------------
# Scale total_reviews
# -----------------------------
review_scaler = MinMaxScaler()
df["review_score"] = review_scaler.fit_transform(
    df[["total_reviews"]]
)

# -----------------------------
# Compute raw competition score
# -----------------------------
df["raw_competition"] = (
    0.7 * df["restaurant_count"] +
    0.3 * df["review_score"] * df["restaurant_count"].max()
)

# -----------------------------
# Normalize competition density (0–1)
# -----------------------------
scaler = MinMaxScaler()
df["competition_density"] = scaler.fit_transform(
    df[["raw_competition"]]
)

# -----------------------------
# Keep only useful columns
# -----------------------------
final_df = df[[
    "city",
    "competition_density",
    "restaurant_count",
    "total_reviews"
]]

# -----------------------------
# Save normalized feature
# -----------------------------
final_df.to_csv(
    "data/city_competition_density.csv",
    index=False
)

# -----------------------------
# Validation
# -----------------------------
print("✅ Competition density normalized")
print(
    final_df
    .sort_values("competition_density", ascending=False)
    .head(10)
)
