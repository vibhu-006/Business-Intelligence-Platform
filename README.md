# AI Business Expansion Recommendation System

An AI-powered Business Expansion Recommendation System that helps businesses identify the most profitable cities for expansion using Machine Learning. The platform analyzes market trends, competition, demand, and demographic factors to predict expected annual profits and recommend optimal expansion locations.

---

## Overview

Expanding a business into a new location involves evaluating multiple factors such as population, competition, purchasing power, and market demand. This project uses Machine Learning to analyze these factors and provide data-driven recommendations for selecting the best cities for expansion.

The system predicts the expected annual profit for a potential new outlet while also evaluating market saturation and generating intelligent recommendations through an interactive dashboard and REST API.

---

## Features

- Predict annual profit for new business locations
- Analyze market saturation
- Recommend the best cities for expansion
- Interactive Streamlit dashboard
- REST API using FastAPI
- Machine Learning model for profit prediction
- Business intelligence dataset generation
- Power BI compatible reports
- Model explainability and feature importance visualization

---

## Tech Stack

### Backend

- Python
- FastAPI

### Machine Learning

- Scikit-learn
- Random Forest Regressor
- Pandas
- NumPy
- Joblib

### Frontend

- Streamlit

### Data Visualization

- Plotly
- Power BI

---

## Project Structure

```
AI-Business-Expansion-Recommendation-System/
│
├── api/
│   └── main.py
│
├── data/
│   ├── expansion_data.csv
│   ├── saturation_results.csv
│   ├── zomato_raw.csv
│   └── ...
│
├── models/
│   ├── profit_model.pkl
│   ├── city_encoder.pkl
│   └── ...
│
├── powerbi/
│   ├── expansion_city_summary.csv
│   ├── expansion_recommendations.csv
│   └── model_explainability.csv
│
├── preprocessing.py
├── recommendation_engine.py
├── saturation_model.py
├── profit_model_real_data.py
├── visualize_model_explainability.py
├── streamlit_app.py
└── README.md
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/vibhu-006/AI-Business-Expansion-Recommendation-System.git
```

### Navigate to the Project Directory

```bash
cd AI-Business-Expansion-Recommendation-System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

If a `requirements.txt` file is unavailable, install the required packages manually:

```bash
pip install fastapi uvicorn streamlit pandas numpy scikit-learn plotly joblib
```

---

## Running the Application

### Start the FastAPI Server

```bash
uvicorn api.main:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

API Documentation:

```
http://127.0.0.1:8000/docs
```

---

### Launch the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

The dashboard will open automatically in your browser.

---

## Machine Learning Workflow

1. Load and preprocess business expansion data.
2. Encode categorical variables.
3. Train a Random Forest Regressor model.
4. Save the trained model.
5. Predict annual profit for candidate cities.
6. Analyze market saturation.
7. Rank cities based on profitability and saturation.
8. Display recommendations through the dashboard and API.

---

## Input Features

The prediction model uses several business and demographic parameters, including:

- City
- Population
- Average Income
- Existing Outlets
- Competition Density
- Demand Index
- Average Order Value
- Market Saturation
- Competition-to-Demand Ratio

---

## Output

The system generates:

- Predicted Annual Profit
- Market Saturation Level
- Expansion Score
- Recommended Cities
- Business Intelligence Reports
- Feature Importance Analysis

---

## API Endpoints

### Predict Profit

```
GET /predict-profit/{city}
```

Predicts the expected annual profit for the selected city.

---

### Get Expansion Recommendations

```
GET /recommend
```

Returns recommended cities based on profitability and market conditions.

---

### Market Saturation

```
GET /saturation/{city}
```

Returns the market saturation level for the selected city.

---

## Applications

- Retail Chain Expansion
- Restaurant Expansion Planning
- Franchise Location Selection
- Market Research
- Business Intelligence
- Investment Decision Support
- Smart Business Planning

---

## Future Enhancements

- Real-time economic data integration
- Geographic Information System (GIS) support
- Deep Learning prediction models
- Interactive map visualizations
- Cloud deployment
- User authentication and role management
- Multi-business support
- Automated report generation

---

## Author

**Vibhu S Murthy**

B.E. Computer Science (Artificial Intelligence & Machine Learning)

Vidyavardhaka College of Engineering, Mysore

GitHub: https://github.com/vibhu-006

---

## License

This project is developed for educational and research purposes. You are free to use, modify, and extend it with appropriate attribution.
