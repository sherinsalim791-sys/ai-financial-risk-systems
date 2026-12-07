# frontend/app.py
import os
import requests
import streamlit as st
import pandas as pd

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

st.set_page_config(page_title="AI Loan Risk Dashboard", page_icon="💰", layout="centered")

st.title("💰 AI-Powered Financial Risk & Loan Decision System")
st.caption("Explainable ML — predictions + SHAP-based reasoning")

with st.form("loan_form"):
    st.subheader("Applicant Details")

    col1, col2 = st.columns(2)
    with col1:
        person_age = st.number_input("Age", 18, 100, 25)
        person_income = st.number_input("Annual Income ($)", 1000, 1_000_000, 55000, step=1000)
        person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
        person_emp_length = st.number_input("Employment Length (years)", 0.0, 60.0, 3.0)
        loan_intent = st.selectbox(
            "Loan Intent",
            ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        )
    with col2:
        loan_grade = st.selectbox("Loan Grade", list("ABCDEFG"))
        loan_amnt = st.number_input("Loan Amount ($)", 500, 100_000, 20000, step=500)
        loan_int_rate = st.number_input("Interest Rate (%)", 0.0, 30.0, 11.5)
        loan_percent_income = st.number_input("Loan % of Income", 0.0, 1.0, 0.36)
        cb_person_default_on_file = st.selectbox("Default on File", ["N", "Y"])
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", 0.0, 50.0, 3.0)

    submitted = st.form_submit_button("🔍 Evaluate Loan Application")

if submitted:
    payload = {
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }

    try:
        resp = requests.post(API_URL, json=payload, timeout=15)
        resp.raise_for_status()
        result = resp.json()
    except Exception as e:
        st.error(f"API error: {e}")
        st.stop()

    st.divider()

    status = result["loan_status"]
    if status == "APPROVED":
        st.success(f"✅ **{status}** — Loan can be granted.")
    else:
        st.error(f"❌ **{status}** — High default risk.")

    col1, col2 = st.columns(2)
    col1.metric("Default Probability", f"{result['default_probability']*100:.2f}%")
    col2.metric("Risk Category", result["risk_category"])

    st.subheader("🔍 Why this decision? (SHAP contributions)")
    contrib = pd.DataFrame(result["top_contributors"])
    contrib = contrib.sort_values("value")
    contrib["impact"] = contrib["value"].apply(
        lambda v: "⬆️ increases risk" if v > 0 else "⬇️ reduces risk"
    )
    st.dataframe(contrib, use_container_width=True)
    st.bar_chart(contrib.set_index("feature")["value"])