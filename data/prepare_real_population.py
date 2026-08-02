import pandas as pd

# -----------------------------
# Load raw population data
# -----------------------------
df = pd.read_csv("data/real_city_population.csv")

# -----------------------------
# Keep only required columns
# -----------------------------
df = df[[
    "City",
    "Population(2011)[3]",
    "State or union territory"
]]

# -----------------------------
# Rename columns (clean names)
# -----------------------------
df.columns = [
    "city",
    "population",
    "state"
]

# -----------------------------
# Clean population numbers
# -----------------------------
df["population"] = (
    df["population"]
    .astype(str)
    .str.replace(",", "")
    .astype(int)
)

# -----------------------------
# Standardize city names
# -----------------------------
df["city"] = (
    df["city"]
    .str.strip()
    .str.title()
)

# -----------------------------
# Save cleaned dataset
# -----------------------------
df.to_csv("data/clean_city_population.csv", index=False)

print("✅ Clean population dataset created")
print(df.head())
