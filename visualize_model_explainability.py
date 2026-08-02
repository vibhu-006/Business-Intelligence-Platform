import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load interpreted importance
# -----------------------------
fi_df = pd.read_csv(
    "data/model_outputs/feature_importance_interpreted.csv"
)

# -----------------------------
# Keep top features only
# -----------------------------
fi_df = fi_df.sort_values(
    by="importance_pct",
    ascending=True
)

# -----------------------------
# Plot horizontal bar chart
# -----------------------------
plt.figure(figsize=(10, 6))
plt.barh(
    fi_df["feature"],
    fi_df["importance_pct"]
)

plt.xlabel("Importance Contribution (%)")
plt.title("Model Explainability: Feature Contribution")

plt.tight_layout()

# -----------------------------
# Save plot
# -----------------------------
plt.savefig(
    "data/model_outputs/feature_importance_plot.png",
    dpi=200
)

plt.show()

print("✅ Explainability plot saved")
