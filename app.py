import streamlit as st
import pandas as pd
from model import model, X  # import trained model & feature list

st.title("🔆 Solar Energy AC Power Prediction")

# Input fields for the user
irradiation = st.number_input("Irradiation", 0.0, 2000.0)
ambient = st.number_input("Ambient Temperature", 0.0, 80.0)
module = st.number_input("Module Temperature", 0.0, 120.0)
dc_power = st.number_input("DC Power", 0.0, 10000.0)
daily_yield = st.number_input("Daily Yield")
total_yield = st.number_input("Total Yield")

if st.button("Predict AC Power"):
    # Prepare input for model
    input_data = pd.DataFrame([[
        dc_power, daily_yield, total_yield,
        ambient, module, irradiation
    ]], columns=X.columns)
    
    result = model.predict(input_data)
    st.success(f"Predicted AC Power: {result[0]:.2f}")
