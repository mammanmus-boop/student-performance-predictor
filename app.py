import streamlit as st
import numpy as np
import joblib

# ── Load saved files ───────────────────────────────────────────────────
model         = joblib.load("student_model.pkl")
scaler        = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")
encoders      = joblib.load("encoders.pkl")

# ── UI ─────────────────────────────────────────────────────────────────
st.title("🎓 Student Performance Predictor")
st.write("Fill in the student details below and click **Predict**.")

inputs = []

for feature in feature_names:
    if feature in encoders:
        # Categorical feature — show a dropdown using original labels
        le = encoders[feature]
        options = list(le.classes_)
        choice = st.selectbox(f"{feature}", options)
        encoded_val = le.transform([choice])[0]
        inputs.append(encoded_val)
    else:
        # Numerical feature — show a number input with basic validation
        val = st.number_input(f"{feature}", min_value=0.0, step=0.1)
        inputs.append(val)

if st.button("Predict"):
    data       = np.array([inputs])
    data       = scaler.transform(data)
    prediction = model.predict(data)
    st.success(f"📊 Predicted Score: {prediction[0]:.2f}")
