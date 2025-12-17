import streamlit as st
import pandas as pd
import joblib
import os

@st.cache_resource
def load_model():
    if not os.path.exists("models/real_estate_model.pkl"):
        import subprocess
        subprocess.run(["python", "train_model.py"], check=True)
    return joblib.load("models/real_estate_model.pkl")

model = load_model()

st.title("Real Estate Investment Advisor")

bhk = st.number_input("BHK", 1, 10, 2)
size = st.number_input("Size (SqFt)", 300, 5000, 1000)
year = st.number_input("Year Built", 1980, 2024, 2015)
age = 2024 - year
floor = st.number_input("Floor No", 0, 50, 2)
total_floors = st.number_input("Total Floors", 1, 60, 10)
schools = st.number_input("Nearby Schools", 0, 10, 3)
parking = st.selectbox("Parking Space", ["Yes", "No"])

parking = 1 if parking == "Yes" else 0

input_df = pd.DataFrame([[
    bhk, size, year, age, floor, total_floors, schools, parking
]], columns=model.feature_names_in_)

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    st.success("Good Investment" if pred == 1 else "Bad Investment")
    st.write(f"Probability: {prob:.2f}")
