import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

@st.cache_resource
def train_model():
    df = pd.read_csv("data/india_housing_prices.csv")

    df["Parking_Space"] = df["Parking_Space"].map({"Yes": 1, "No": 0})
    df["Age_of_Property"] = 2025 - df["Year_Built"]

    features = [
        "BHK",
        "Size_in_SqFt",
        "Year_Built",
        "Age_of_Property",
        "Floor_No",
        "Total_Floors",
        "Nearby_Schools",
        "Parking_Space"
    ]

    X = df[features]
    y = df["Price_in_Lakhs"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    return model


# ---------------- UI ----------------

st.title("🏠 Real Estate Investment Advisor")

model = train_model()

bhk = st.number_input("BHK", 1, 10, 2)
size = st.number_input("Size in SqFt", 300, 5000, 1000)
year = st.number_input("Year Built", 1990, 2025, 2015)
floor = st.number_input("Floor No", 0, 50, 3)
total_floor = st.number_input("Total Floors", 1, 60, 10)
schools = st.number_input("Nearby Schools", 0, 10, 2)
parking = st.selectbox("Parking Space", ["Yes", "No"])

if st.button("Predict Price"):
    parking_val = 1 if parking == "Yes" else 0
    age = 2025 - year

    input_df = pd.DataFrame([{
        "BHK": bhk,
        "Size_in_SqFt": size,
        "Year_Built": year,
        "Age_of_Property": age,
        "Floor_No": floor,
        "Total_Floors": total_floor,
        "Nearby_Schools": schools,
        "Parking_Space": parking_val
    }])

    price = model.predict(input_df)[0]
    st.success(f"Estimated Price: ₹ {price:.2f} Lakhs")
