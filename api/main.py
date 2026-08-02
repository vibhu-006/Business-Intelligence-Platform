import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))



from fastapi import FastAPI
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

app = FastAPI(title="Expansion Intelligence API")

DATA_DIR = os.path.join(BASE_DIR, "..", "data")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

df = pd.read_csv(os.path.join(DATA_DIR, "expansion_data.csv"))
saturation_df = pd.read_csv(os.path.join(DATA_DIR, "saturation_results.csv"))

model = joblib.load(os.path.join(MODEL_DIR, "profit_model.pkl"))
le = joblib.load(os.path.join(MODEL_DIR, "city_encoder.pkl"))




@app.get("/")
def home():
    return {"message": "Expansion Intelligence API is running 🚀"}

@app.get("/predict-profit/{city}")
def predict_profit(city: str):
    if city not in df["city"].values:
        return {"error": "City not found"}

    city_data = df[df["city"] == city].iloc[0]

    input_row = [[
        le.transform([city])[0],
        city_data["population"],
        city_data["avg_income"],
        int(city_data["num_outlets"]) + 1,
        city_data["competition_density"],
        city_data["avg_order_value"],
        city_data["demand_index"],
        city_data["competition_density"] / city_data["demand_index"]
    ]]

    profit = model.predict(input_row)[0]

    return {
        "city": city,
        "predicted_profit": int(profit)
    }

@app.get("/saturation/{city}")
def saturation(city: str):
    row = saturation_df[saturation_df["city"] == city]
    if row.empty:
        return {"error": "City not found"}

    return row.to_dict(orient="records")[0]

@app.get("/recommend")
def recommend():
    return saturation_df.sort_values("optimal_outlets", ascending=False).to_dict(
        orient="records"
    )
