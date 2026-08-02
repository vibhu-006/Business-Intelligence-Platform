import pandas as pd

# -----------------------------
# Load feature importance
# -----------------------------
fi_df = pd.read_csv(
    "data/model_outputs/feature_importance_real.csv"
)

# -----------------------------
# Normalize importance (0–100%)
# -----------------------------
fi_df["importance_pct"] = (
    fi_df["importance"] / fi_df["importance"].sum()
) * 100

# -----------------------------
# Sort for clarity
# -----------------------------
fi_df = fi_df.sort_values(
    by="importance_pct",
    ascending=False
)

# -----------------------------
# Save interpreted version
# -----------------------------
fi_df.to_csv(
    "data/model_outputs/feature_importance_interpreted.csv",
    index=False
)

# -----------------------------
# Print insight
# -----------------------------
print("🔍 MODEL EXPLAINABILITY SUMMARY")
print("--------------------------------")
for _, row in fi_df.iterrows():
    print(
        f"{row['feature']:30s} → {row['importance_pct']:.2f}%"
    )
