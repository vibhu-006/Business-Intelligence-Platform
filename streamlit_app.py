import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# ======================================================
# CONFIG
# ======================================================
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Ecommerce Development",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# GLOBAL STYLES (MODERN SAAS LOOK)
# ======================================================
st.markdown("""
<style>
body {
    background-color: #0D1117;
    color: #E6EDF3;
}

h1, h2, h3 {
    color: #F0F6FC;
    font-weight: 700;
}

.subtle {
    color: #8B949E;
    font-size: 14px;
}

.card {
    background: linear-gradient(145deg, #161B22, #0D1117);
    border: 1px solid #30363D;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

.card:hover {
    border-color: #58A6FF;
    transition: 0.2s ease;
}

.metric-value {
    font-size: 30px;
    font-weight: 700;
}

.badge-low {
    background-color: #238636;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    color: white;
}

.badge-medium {
    background-color: #D29922;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    color: white;
}

.badge-high {
    background-color: #DA3633;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    color: white;
}

.footer {
    text-align: center;
    color: #8B949E;
    font-size: 12px;
    margin-top: 60px;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# HELPERS
# ======================================================
def api_get(path):
    try:
        return requests.get(f"{API_URL}{path}", timeout=4)
    except requests.exceptions.ConnectionError:
        st.error("❌ Backend API not running. Start FastAPI first.")
        st.stop()

def badge(status):
    if status == "Low":
        return '<span class="badge-low">LOW RISK</span>'
    elif status == "Medium":
        return '<span class="badge-medium">MEDIUM RISK</span>'
    else:
        return '<span class="badge-high">HIGH RISK</span>'

# ======================================================
# HEADER
# ======================================================
st.markdown("""
<h1>Expansion Intelligence Platform</h1>
<p class="subtle">
AI-powered decision system for data-driven business expansion
</p>
""", unsafe_allow_html=True)

# ======================================================
# SIDEBAR – CONTROL PANEL
# ======================================================
st.sidebar.markdown("## 🎛️ Scenario Controls")

cities = [
    "Mysuru", "Mangalore", "Hubli-Dharwad", "Bengaluru",
    "Pune", "Coimbatore", "Kochi", "Indore", "Jaipur", "Trichy"
]

city = st.sidebar.selectbox("Select City", cities)

risk_appetite = st.sidebar.slider(
    "Risk Appetite",
    1, 10, 5,
    help="Higher value allows moderate saturation risk"
)

safe_only = st.sidebar.toggle("Show only low-risk cities", value=False)
ceo_mode = st.sidebar.toggle("CEO Mode (Executive Summary)", value=True)

st.sidebar.markdown("---")
st.sidebar.caption("Powered by ML + FastAPI + Streamlit")

# ======================================================
# MAIN TABS
# ======================================================
tab1, tab2, tab3 = st.tabs([
    "📊 Decision Dashboard",
    "📈 Market Insights",
    "🧠 Model Transparency"
])

# ======================================================
# TAB 1 – DECISION DASHBOARD
# ======================================================
with tab1:
    st.subheader("Expansion Decision Summary")

    profit = api_get(f"/predict-profit/{city}").json()["predicted_profit"]
    sat = api_get(f"/saturation/{city}").json()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="subtle">Predicted Annual Profit</div>
            <div class="metric-value">₹ {profit:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="subtle">Optimal Outlet Count</div>
            <div class="metric-value">{sat["optimal_outlets"]}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="subtle">Market Risk</div>
            <div style="margin-top:10px;">{badge(sat["saturation_status"])}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🧠 AI Recommendation")

    if sat["saturation_status"] == "High" and risk_appetite < 7:
        st.error(f"Expansion in **{city}** is not recommended due to high saturation.")
        st.info("Consider secondary cities with lower competition.")
    elif sat["saturation_status"] == "Medium" and risk_appetite >= 7:
        st.warning(f"{city} has moderate risk. Expansion viable under aggressive strategy.")
    else:
        st.success(f"Expansion in **{city}** is viable with acceptable risk.")

# ======================================================
# TAB 2 – MARKET INSIGHTS
# ======================================================
with tab2:
    st.subheader("Market Opportunity Analysis")

    rec_df = pd.DataFrame(api_get("/recommend").json())

    if safe_only:
        rec_df = rec_df[rec_df["saturation_status"] != "High"]

    fig = px.scatter(
        rec_df,
        x="optimal_outlets",
        y="city",
        color="saturation_status",
        size="optimal_outlets",
        size_max=35,
        template="plotly_dark",
        labels={
            "optimal_outlets": "Expansion Capacity",
            "city": "City"
        }
    )

    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🏆 Top Expansion Targets")

    for _, row in rec_df.head(3).iterrows():
        st.markdown(f"""
        <div class="card">
            <strong>{row['city']}</strong><br>
            <span class="subtle">
            Optimal outlets: {row['optimal_outlets']} ·
            Risk: {row['saturation_status']}
            </span>
        </div>
        """, unsafe_allow_html=True)

# ======================================================
# TAB 3 – MODEL TRANSPARENCY
# ======================================================
with tab3:
    st.subheader("Why does the model recommend this?")

    fi_df = pd.read_csv(
        "data/model_outputs/feature_importance_interpreted.csv"
    )

    fig = px.bar(
        fi_df,
        x="importance_pct",
        y="feature",
        orientation="h",
        template="plotly_dark",
        labels={
            "importance_pct": "Contribution (%)",
            "feature": "Feature"
        }
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"The model is primarily driven by **{fi_df.iloc[0]['feature'].replace('_',' ')}**, "
        "indicating that market structure and scale strongly influence profitability."
    )

    with st.expander("Model Governance & Limitations"):
        st.markdown("""
        - Uses public proxy datasets (Census, Zomato)
        - Predictions support, not replace, human decisions
        - Periodic retraining recommended
        """)

# ======================================================
# FOOTER
# ======================================================
st.markdown("""
<div class="footer">
Expansion Intelligence Platform · AI-powered decision support system<br>
Built using Machine Learning, FastAPI, Streamlit & Power BI
</div>
""", unsafe_allow_html=True)
