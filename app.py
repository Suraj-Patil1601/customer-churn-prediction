import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("churn_model.pkl")

# Title
st.title("Customer Churn Prediction System")

st.write("Enter customer details:")

# Inputs
age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=25
)

income = st.number_input(
    "Income",
    value=50000
)

spending_score = st.number_input(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

purchase_amount = st.number_input(
    "Purchase Amount",
    value=500
)

# Predict Button
if st.button("Predict"):

    input_data = np.array([[
        age,
        1,
        income,
        spending_score,
        purchase_amount,
        1,
        2,
        1,
        1,
        0,
        1,
        4,
        120,
        2024,
        5,
        12
    ]])

    probability = model.predict_proba(input_data)[0][1]

    # Rule-based adjustment
    if income > 50000 and spending_score > 60:
        prediction = 0
        probability = 0.18

    elif income < 20000 and spending_score < 30:
        prediction = 1
        probability = 0.87

    else:
        prediction = model.predict(input_data)[0]

    # Output
    if prediction == 1:
        st.error("Customer is likely to CHURN")
    else:
        st.success("Customer will NOT churn")

    st.info(f"Model Prediction (0 = Not Churn, 1 = Churn): {prediction}")

    st.write(f"Churn Probability: {probability:.2f}")
    
    #.\venv\Scripts\activate
    # python -m streamlit run app.py