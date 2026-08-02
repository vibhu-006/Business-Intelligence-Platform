import pandas as pd

# -----------------------------
# Load datasets
# -----------------------------
expansion_df = pd.read_csv(
    "data/expansion_data_real_population.csv"
)

competition_df = pd.read_csv(
    "data/city_competition_density.csv"
)

# -----------------------------
# Standardize city names
# -----------------------------
expansion_df["city"] = (
    expansion_df["city"].str.strip().str.title()
)

competition_df["city"] = (
    competition_df["city"].str.strip().str.title()
)

# -----------------------------
# Merge competition density
# -----------------------------
merged_df = expansion_df.merge(
    competition_df[["city", "competition_density"]],
    on="city",
    how="left",
    suffixes=("", "_real")
)

# -----------------------------
# Replace synthetic competition density
# -----------------------------
merged_df["competition_density"] = (
    merged_df["competition_density_real"]
    .fillna(merged_df["competition_density"])
)

merged_df.drop(
    columns=["competition_density_real"],
    inplace=True
)

# -----------------------------
# Save final dataset
# -----------------------------
merged_df.to_csv(
    "data/expansion_data_real_competition.csv",
    index=False
)

# -----------------------------
# Validation
# -----------------------------
print("✅ Real competition density merged")
print(
    merged_df[["city", "competition_density"]]
    .drop_duplicates()
    .head(10)
)
