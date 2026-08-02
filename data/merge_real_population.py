import pandas as pd

# -----------------------------
# Load datasets
# -----------------------------
expansion_df = pd.read_csv("data/expansion_data.csv")
population_df = pd.read_csv("data/clean_city_population.csv")

# -----------------------------
# Standardize city names
# -----------------------------
expansion_df["city"] = expansion_df["city"].str.strip().str.title()
population_df["city"] = population_df["city"].str.strip().str.title()

# -----------------------------
# Merge real population
# -----------------------------
merged_df = expansion_df.merge(
    population_df[["city", "population"]],
    on="city",
    how="left",
    suffixes=("", "_real")
)

# -----------------------------
# Replace synthetic population
# -----------------------------
merged_df["population"] = merged_df["population_real"].fillna(
    merged_df["population"]
)

merged_df.drop(columns=["population_real"], inplace=True)

# -----------------------------
# Save updated dataset
# -----------------------------
merged_df.to_csv("data/expansion_data_real_population.csv", index=False)

# -----------------------------
# Validation
# -----------------------------
print("✅ Real population merged successfully")
print(
    merged_df[["city", "population"]]
    .drop_duplicates()
    .head(10)
)
