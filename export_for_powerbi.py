import pandas as pd

# -----------------------------
# Load datasets
# -----------------------------
expansion_df = pd.read_csv(
    "data/expansion_data_real_competition.csv"
)

recommendations_df = pd.read_json(
    "http://127.0.0.1:8000/recommend"
)

saturation_df = pd.read_csv(
    "data/city_competition_density.csv"
)

feature_importance_df = pd.read_csv(
    "data/model_outputs/feature_importance_interpreted.csv"
)

# -----------------------------
# Prepare Expansion Summary
# -----------------------------
expansion_summary = (
    expansion_df.groupby("city")
    .agg(
        avg_population=("population", "mean"),
        avg_competition=("competition_density", "mean"),
        avg_income=("avg_income", "mean")
    )
    .reset_index()
)

# -----------------------------
# Save Power BI tables
# -----------------------------
expansion_summary.to_csv(
    "powerbi/expansion_city_summary.csv",
    index=False
)

recommendations_df.to_csv(
    "powerbi/expansion_recommendations.csv",
    index=False
)

feature_importance_df.to_csv(
    "powerbi/model_explainability.csv",
    index=False
)

print("✅ Power BI export files created")
