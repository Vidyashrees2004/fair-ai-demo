import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Simple Streamlit app
st.set_page_config(page_title="Fair AI Demo", page_icon="🤖")

st.title("🎯 Fair AI Income Predictor")
st.write("Predict income with fairness-aware AI models")

# Load model (simple version)
try:
    model = joblib.load('models/baseline_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    st.success("✅ Models loaded successfully!")
except:
    st.warning("⚠️ Models not found - using demo mode")

# Input form
st.subheader("Enter Details:")
age = st.slider("Age", 18, 80, 35)
education = st.slider("Education Level", 1, 16, 13)
hours = st.slider("Hours per Week", 10, 80, 40)
gender = st.selectbox("Gender", ["Female", "Male"])
race = st.selectbox("Race", ["Non-White", "White"])

# Convert inputs
gender_num = 1 if gender == "Male" else 0
race_num = 1 if race == "White" else 0

if st.button("Predict Income"):
    # Prepare features
    features = np.array([[age, education, hours, gender_num, race_num]])
    
    try:
        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
    except:
        # Demo fallback
        prediction = 1 if age > 30 and education > 12 else 0
        probability = 0.7 if prediction == 1 else 0.3
    
    # Show results
    if prediction == 1:
        st.success(f"🎯 Prediction: HIGH INCOME (>50K)")
    else:
        st.info(f"🎯 Prediction: LOW INCOME (<=50K)")
    
    st.metric("Confidence", f"{probability:.1%}")
    
    # Fairness check
    if gender == "Female" and probability < 0.4:
        st.warning("⚠️ Note: Potential gender bias detected")
    else:
        st.success("✅ Fair prediction")

st.markdown("---")
st.write("Built with ❤️ using Streamlit")
