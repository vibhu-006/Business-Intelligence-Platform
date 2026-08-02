import pandas as pd
import numpy as np

df = pd.read_csv("data\expansion_data.csv")

results = []

for city in df["city"].unique():
    city_df = df[df["city"] == city]

    # Average profit per outlet count
    avg_profit_by_outlet = (
        city_df.groupby("num_outlets")["annual_profit"]
        .mean()
        .sort_index()
    )

    outlets = avg_profit_by_outlet.index.values
    profits = avg_profit_by_outlet.values

    # If too little variation, mark as Low by default
    if len(outlets) < 3:
        results.append({
            "city": city,
            "optimal_outlets": 1,
            "saturation_status": "Low"
        })
        continue

    # Smooth profits (rolling mean)
    profits_smooth = pd.Series(profits).rolling(
        window=2, min_periods=1
    ).mean().values

    pct_change = np.diff(profits_smooth) / profits_smooth[:-1]

    avg_growth = np.mean(pct_change)
    negative_trend = np.sum(pct_change < 0)

    if avg_growth < 0:
        saturation = "High"
    elif avg_growth < 0.05:
        saturation = "Medium"
    else:
        saturation = "Low"

    optimal_outlets = outlets[np.argmax(profits_smooth)]
    optimal_outlets = max(1, int(optimal_outlets))

    results.append({
        "city": city,
        "optimal_outlets": optimal_outlets,
        "saturation_status": saturation
    })

saturation_df = pd.DataFrame(results)
print(saturation_df)
saturation_df = pd.DataFrame(results)
saturation_df.to_csv("data/saturation_results.csv", index=False)
