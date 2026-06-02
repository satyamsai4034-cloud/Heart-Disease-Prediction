import streamlit as st
import pickle
import numpy as np

# Set page configuration
st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

# Load model and scaler
model = pickle.load(open("knn_heart_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# App title
st.title("❤️ Heart Disease Prediction")
st.write("Enter your health metrics below to predict the likelihood of heart disease")

# Create input columns
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=0, max_value=100, value=50)
    sex = st.selectbox("Sex (0=Female, 1=Male)", options=[0, 1])
    cp = st.slider("Chest Pain Type (0-3)", min_value=0, max_value=3, value=0)
    trestbps = st.slider("Resting Blood Pressure (mmHg)", min_value=80, max_value=200, value=120)
    chol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=400, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (0=No, 1=Yes)", options=[0, 1])
    restecg = st.slider("Resting ECG (0-2)", min_value=0, max_value=2, value=0)

with col2:
    thalach = st.slider("Max Heart Rate Achieved", min_value=60, max_value=202, value=150)
    exang = st.selectbox("Exercise Induced Angina (0=No, 1=Yes)", options=[0, 1])
    oldpeak = st.slider("ST Depression (0-6.2)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)
    slope = st.slider("ST Segment Slope (0-2)", min_value=0, max_value=2, value=1)
    ca = st.slider("Coronary Arteries (0-4)", min_value=0, max_value=4, value=0)
    thal = st.slider("Thalassemia (0-3)", min_value=0, max_value=3, value=0)

# Make prediction
if st.button("🔍 Predict", type="primary"):
    # Prepare input data
    values = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    data = np.array(values).reshape(1, -1)
    
    # Scale data
    data_scaled = scaler.transform(data)
    
    # Make prediction
    prediction = model.predict(data_scaled)[0]
    
    # Display result
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error("⚠️ Heart Disease Detected")
        st.write("Please consult with a healthcare professional for further evaluation.")
    else:
        st.success("✅ No Heart Disease Detected")
        st.write("Your heart health metrics look good!")

# Add footer
st.divider()
st.caption("📌 Disclaimer: This prediction is based on a machine learning model and should not be used as a substitute for professional medical advice.")