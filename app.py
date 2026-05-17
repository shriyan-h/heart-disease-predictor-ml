import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('standard_scaler.pkl')

st.title("❤️ Heart Disease Predictor")
st.write("Fill in the patient details below to predict heart disease risk.")

# Input fields
age = st.number_input("Age", min_value=1, max_value=120, value=52)

sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
                  format_func=lambda x: {0:"Typical Angina", 1:"Atypical Angina",
                                         2:"Non-Anginal Pain", 3:"Asymptomatic"}[x])

trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=125)

chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=212)

fbs = st.selectbox("Fasting Blood Sugar > 120mg/dl", [0, 1],
                   format_func=lambda x: "No" if x == 0 else "Yes")

restecg = st.selectbox("Resting ECG", [0, 1, 2])

thalch = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=168)

exang = st.selectbox("Exercise Induced Angina", [0, 1],
                     format_func=lambda x: "No" if x == 0 else "Yes")

oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, value=1.0)

slope = st.selectbox("Slope of ST Segment", [0, 1, 2])

ca = st.number_input("Number of Major Vessels (0-3)", min_value=0.0, max_value=3.0, value=2.0)

thal = st.selectbox("Thal", [0, 1, 2])

# Predict button
if st.button("Predict"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                            restecg, thalch, exang, oldpeak, slope, ca, thal]])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    if prediction[0] == 1:
        st.error(f"⚠️ High Risk — This person is likely to have Heart Disease")
    else:
        st.success(f"✅ Low Risk — This person is likely NOT to have Heart Disease")
    
    st.write(f"**Confidence:** {probability * 100:.2f}%")