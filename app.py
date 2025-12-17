import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Real Estate Price Predictor", layout="wide")

# Load model (lightweight & fast)
@st.cache_resource
def load_model():
    return joblib.load("models/real_estate_model.pkl")

model = load_model()

# Feature order MUST match training
FEATURES = [
    "BHK",
    "Size_in_SqFt",
    "Year_Built",
    "Age_of_Property",
    "Floor_No",
    "Total_Floors",
    "Nearby_Schools",
    "Parking_Space"
]

st.title("🏠 Real Estate Price Prediction App")

# ---------------- LAYOUT ----------------
left_col, right_col = st.columns([1, 1.2])

# ========== LEFT SIDE (INPUT TABLE) ==========
with left_col:
    st.subheader("🔧 Enter Property Details")

    bhk = st.number_input("BHK", 1, 10, 2)
    size = st.number_input("Size (Sq Ft)", 300, 10000, 1200)
    year = st.number_input("Year Built", 1980, 2025, 2015)
    age = st.number_input("Age of Property", 0, 50, 8)
    floor = st.number_input("Floor No", 0, 50, 2)
    total_floors = st.number_input("Total Floors", 1, 60, 10)
    schools = st.number_input("Nearby Schools", 0, 10, 3)
    parking = st.selectbox("Parking Available", ["Yes", "No"])

    parking_val = 1 if parking == "Yes" else 0

    input_df = pd.DataFrame([[
        bhk,
        size,
        year,
        age,
        floor,
        total_floors,
        schools,
        parking_val
    ]], columns=FEATURES)

    st.markdown("### 📋 Input Summary")
    st.dataframe(input_df, use_container_width=True)

# ========== RIGHT SIDE (PREDICTION) ==========
with right_col:
    st.subheader("📈 Price Prediction")

    if st.button("Predict Price 💰", use_container_width=True):
        prediction = model.predict(input_df)[0]

        st.success("✅ Prediction Successful")
        st.metric(
            label="Estimated Property Price",
            value=f"₹ {prediction:.2f} Lakhs"
        )

        st.info("Fast Linear Regression model used for real-time prediction")

