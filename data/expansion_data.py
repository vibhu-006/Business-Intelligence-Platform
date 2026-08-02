import pandas as pd
import numpy as np
import random

cities = [
    "Mysuru", "Mangalore", "Hubli-Dharwad", "Bengaluru",
    "Pune", "Coimbatore", "Kochi", "Indore", "Jaipur", "Trichy"
]

data = []

for city in cities:
    for _ in range(20):  # 20 samples per city
        population = random.randint(300000, 12000000)
        avg_income = random.randint(18000, 45000)
        num_outlets = random.randint(0, 6)
        competition_density = random.randint(5, 30)
        avg_order_value = random.randint(250, 600)
        demand_index = round(random.uniform(0.3, 0.9), 2)

        # Business logic for profit
        base_profit = (
        (population ** 0.6) * 120 +
        (avg_income ** 0.8) * 90 +
        (avg_order_value ** 1.2) * 150 +
        (demand_index ** 1.5) * 600000
)

        competition_penalty = (competition_density ** 1.3) * 25000
        saturation_penalty = (num_outlets ** 1.8) * 180000

        noise = random.randint(-200000, 200000)

        annual_profit = base_profit - competition_penalty - saturation_penalty + noise
        annual_profit = max(200000, int(annual_profit))


        data.append([
            city, population, avg_income, num_outlets,
            competition_density, avg_order_value,
            demand_index, annual_profit
        ])

df = pd.DataFrame(data, columns=[
    "city", "population", "avg_income", "num_outlets",
    "competition_density", "avg_order_value",
    "demand_index", "annual_profit"
])

df.to_csv("expansion_data.csv", index=False)
print(df.head())
