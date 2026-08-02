import pandas as pd

# -----------------------------
# Load raw Zomato data
# -----------------------------
df = pd.read_csv("data/zomato_raw.csv")

# -----------------------------
# Keep relevant columns
# -----------------------------
df = df[[
    "city",
    "rating",
    "rating_count",
    "cost_for_two"
]]

# -----------------------------
# Clean city names
# -----------------------------
df["city"] = (
    df["city"]
    .astype(str)
    .str.strip()
    .str.title()
)

# -----------------------------
# Convert numeric columns safely
# -----------------------------
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")
df["cost_for_two"] = pd.to_numeric(df["cost_for_two"], errors="coerce")

# -----------------------------
# Aggregate at city level
# -----------------------------
competition_df = (
    df.groupby("city")
    .agg(
        restaurant_count=("city", "count"),
        avg_rating=("rating", "mean"),
        avg_cost_for_two=("cost_for_two", "mean"),
        total_reviews=("rating_count", "sum")
    )
    .reset_index()
)

# -----------------------------
# Fill missing values
# -----------------------------
competition_df.fillna(0, inplace=True)

# -----------------------------
# Save competition proxy
# -----------------------------
competition_df.to_csv(
    "data/city_competition_proxy.csv",
    index=False
)

# -----------------------------
# Validation
# -----------------------------
print("✅ Competition proxy created")
print(competition_df.sort_values(
    by="restaurant_count",
    ascending=False
).head(10))
