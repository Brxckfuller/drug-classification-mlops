import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

model = joblib.load(MODEL_PATH)

st.title("Drug Classification App")

age = st.number_input("Age", min_value=0, max_value=120, value=45)

sex = st.selectbox(
    "Sex",
    ["M", "F"]
)

bp = st.selectbox(
    "Blood Pressure",
    ["LOW", "NORMAL", "HIGH"]
)

cholesterol = st.selectbox(
    "Cholesterol",
    ["NORMAL", "HIGH"]
)

na_to_k = st.number_input(
    "Na_to_K Ratio",
    min_value=0.0,
    value=15.5
)

if st.button("Predict Drug"):

    input_data = pd.DataFrame(
        [{
            "Age": age,
            "Sex": sex,
            "BP": bp,
            "Cholesterol": cholesterol,
            "Na_to_K": na_to_k
        }]
    )

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Drug: {prediction}")