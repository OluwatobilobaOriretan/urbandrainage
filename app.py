import streamlit as st
import numpy as np
import joblib

# ==============================
# Load trained Urban model and scaler
# ==============================
model = joblib.load("Urban_model.pkl")
scaler = joblib.load("Urban_scaler.pkl")

# ==============================
# App title and description
# ==============================
st.title("🌊 Urban drainage analysis")
st.write("Enter rainfall and catchment parameters to predict flood risk.")

# ==============================
# User inputs
# ==============================
rainfall_intensity = st.number_input(
    "Rainfall Intensity (mm/hr)", min_value=0.0, value=10.5
)

rainfall_duration = st.number_input(
    "Rainfall Duration (hours)", min_value=0.0, value=2.0
)

catchment_area = st.number_input(
    "Catchment Area (km²)", min_value=0.0, value=5.0
)

impervious_surface = st.number_input(
    "Impervious Surface (%)", min_value=0.0, max_value=100.0, value=40.0
)

slope = st.number_input(
    "Slope (%)", min_value=0.0, value=3.0
)

soil_infiltration = st.number_input(
    "Soil Infiltration Rate (mm/hr)", min_value=0.0, value=8.0
)

# ==============================
# Prediction button
# ==============================
if st.button("Predict Flood Risk"):

    # Prepare input data
    input_data = np.array([[rainfall_intensity, rainfall_duration,
                            catchment_area, impervious_surface,
                            slope, soil_infiltration]])

    # Scale input data
    input_data_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_data_scaled)

    st.success(f"🚨 Predicted Flood Risk: {prediction[0]:.2f}")
