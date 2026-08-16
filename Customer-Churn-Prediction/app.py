import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")

# Load trained model
model_path = Path(__file__).parent / "model.pkl"
model = joblib.load(model_path)

st.title("📊 Customer Churn Prediction")
st.write("Enter customer information to predict whether the customer is likely to churn.")

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100, 35)
    tenure = st.number_input("Tenure", 0, 10, 5)

with col2:
    balance = st.number_input("Balance", 0.0, 300000.0, 75000.0)
    products = st.selectbox("Number of Products", [1, 2, 3, 4])
    credit_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
    active_member = st.selectbox("Is Active Member?", ["Yes", "No"])
    salary = st.number_input("Estimated Salary", 0.0, 200000.0, 75000.0)

if st.button("Predict Churn"):

    data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": 1 if credit_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": salary
    }])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.subheader("Prediction")

    if prediction == 1:
        st.error(f"Customer is likely to churn. Churn probability: {probability:.1%}")
    else:
        st.success(f"Customer is likely to stay. Churn probability: {probability:.1%}")

st.divider()

st.subheader("Project Information")
st.write("Model: Random Forest Classifier")
st.write("Dataset: Churn Modelling")
st.write("Test Accuracy: 86.05%")
