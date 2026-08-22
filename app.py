import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

#MainMenu {visibility: hidden;}
header[data-testid="stHeader"] {
    background: #2b2f6b;
    height: 3.2rem;
}
footer {visibility: hidden;}

.stApp {
    background: #eef0fb;
    font-family: 'Poppins', sans-serif;
}

section[data-testid="stSidebar"] {
    background: #2b2f6b;
}
section[data-testid="stSidebar"] * {
    color: #ffffff !important;
    font-family: 'Poppins', sans-serif;
}
section[data-testid="stSidebar"] h3 {
    font-weight: 700;
    font-size: 1.3rem !important;
    margin-bottom: 1rem;
}

.page-title {
    background: #2b2f6b;
    padding: 2rem 2.2rem 1.6rem 2.2rem;
    border-radius: 0 0 24px 24px;
    margin: -1rem -1rem 1.6rem -1rem;
}
.page-title h1 {
    color: #ffffff !important;
    font-weight: 800;
    font-size: 2.6rem;
    margin: 0;
}
.page-title p {
    color: #c7cbf0 !important;
    font-size: 1.15rem;
    margin: 0.3rem 0 0 0;
}

.input-card {
    background: #ffffff;
    border-radius: 20px;
    padding: 1.8rem 2rem;
    box-shadow: 0 6px 18px rgba(43, 47, 107, 0.1);
    margin-bottom: 1.6rem;
}
.input-card h3 {
    color: #2b2f6b !important;
    font-weight: 700 !important;
    font-size: 1.4rem !important;
    margin: 0 0 1rem 0 !important;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border-radius: 18px;
    padding: 1.3rem 1.4rem;
    box-shadow: 0 6px 18px rgba(43, 47, 107, 0.12);
    border: none;
}
div[data-testid="stMetric"] label {
    color: #6b6f9e !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #2b2f6b !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}

.stButton button {
    background: #2b2f6b;
    color: #ffffff;
    border-radius: 12px;
    font-weight: 600;
    padding: 0.6rem 1.6rem;
    border: none;
}
.stButton button:hover {
    background: #3d42a0;
    color: #ffffff;
}

.result-card {
    border-radius: 20px;
    padding: 1.8rem 2rem;
    margin-top: 1.2rem;
    box-shadow: 0 6px 18px rgba(43, 47, 107, 0.1);
}
.result-card h3 {
    font-weight: 700 !important;
    font-size: 1.4rem !important;
    margin: 0 0 0.6rem 0 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-title">
    <h1>Customer Churn Risk Predictor</h1>
    <p>Estimates cancellation likelihood from usage and billing patterns</p>
</div>
""", unsafe_allow_html=True)

model = joblib.load('model.pkl')
encoders = joblib.load('encoders.pkl')
columns = joblib.load('columns.pkl')

st.markdown('<div class="input-card"><h3>Customer Details</h3>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
    contract = st.selectbox("Contract Type", encoders['Contract'].classes_)

with col2:
    internet = st.selectbox("Internet Service", encoders['InternetService'].classes_)
    payment = st.selectbox("Payment Method", encoders['PaymentMethod'].classes_)
    paperless = st.selectbox("Paperless Billing", encoders['PaperlessBilling'].classes_)

st.markdown('</div>', unsafe_allow_html=True)

if st.button("Predict Churn Risk"):
    row = {col: 0 for col in columns}
    row['tenure'] = tenure
    row['MonthlyCharges'] = monthly_charges
    row['TotalCharges'] = monthly_charges * tenure
    row['Contract'] = encoders['Contract'].transform([contract])[0]
    row['InternetService'] = encoders['InternetService'].transform([internet])[0]
    row['PaymentMethod'] = encoders['PaymentMethod'].transform([payment])[0]
    row['PaperlessBilling'] = encoders['PaperlessBilling'].transform([paperless])[0]

    input_df = pd.DataFrame([row])[columns]
    prob = model.predict_proba(input_df)[0][1]

    if prob > 0.5:
        bg = "#fdecea"
        text_color = "#a13327"
        label = "High Risk of Churn"
    else:
        bg = "#e9f7ef"
        text_color = "#1e6b3a"
        label = "Low Risk of Churn"

    st.markdown(f"""
    <div class="result-card" style="background:{bg};">
        <h3 style="color:{text_color};">{label}</h3>
        <p style="font-size:1.1rem; color:{text_color}; margin:0;">Estimated churn probability: {prob*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)
