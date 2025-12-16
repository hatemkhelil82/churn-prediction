import streamlit as st
import pandas as pd
import joblib

# -----------------------
# LOAD MODEL
# -----------------------
model = joblib.load("random_forest_model.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("📉 Customer Churn Prediction")

st.markdown("Entrez les informations client (données réelles) puis cliquez sur **Predict**.")

# -----------------------
# ENCODING FUNCTIONS
# -----------------------
def encode_yes_no(val):
    return 1 if val == "Yes" else 0

def encode_gender(val):
    return 1 if val == "Male" else 0

def encode_multiple_lines(val):
    return {"No": 0, "Yes": 1, "No phone service": 2}[val]

def encode_internet(val):
    return {"DSL": 0, "Fiber optic": 1, "No": 2}[val]

def encode_service(val):
    return {"No": 0, "Yes": 1, "No internet service": 2}[val]

def encode_contract(val):
    return {"Month-to-month": 0, "One year": 1, "Two year": 2}[val]

def encode_payment(val):
    return {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3
    }[val]

# -----------------------
# UI INPUTS
# -----------------------
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

with col3:
    tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

monthly = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
total = st.number_input("Total Charges", min_value=0.0, value=500.0)

# -----------------------
# ENCODE INPUT DATA
# -----------------------
input_df = pd.DataFrame([{
    "gender": encode_gender(gender),
    "SeniorCitizen": senior,
    "Partner": encode_yes_no(partner),
    "Dependents": encode_yes_no(dependents),
    "tenure": tenure,
    "PhoneService": encode_yes_no(phone),
    "MultipleLines": encode_multiple_lines(multiple),
    "InternetService": encode_internet(internet),
    "OnlineSecurity": encode_service(security),
    "OnlineBackup": encode_service(backup),
    "DeviceProtection": encode_service(device),
    "TechSupport": encode_service(tech),
    "StreamingTV": encode_service(tv),
    "StreamingMovies": encode_service(movies),
    "Contract": encode_contract(contract),
    "PaperlessBilling": encode_yes_no(paperless),
    "PaymentMethod": encode_payment(payment),
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

# -----------------------
# PREDICTION
# -----------------------
if st.button("🔮 Predict"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"❌ Churn predicted — Probability: {prob:.2%}")
    else:
        st.success(f"✅ No Churn predicted — Probability: {(1 - prob):.2%}")

    st.subheader("Encoded data sent to the model")
    st.dataframe(input_df)
