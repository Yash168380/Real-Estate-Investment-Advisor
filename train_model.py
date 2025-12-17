import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

df = pd.read_csv("data/india_housing_prices.csv")

df["Parking_Space"] = df["Parking_Space"].map({"Yes": 1, "No": 0})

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
y = df["Good_Investment"]

model = RandomForestClassifier(
    n_estimators=40,
    max_depth=8,
    random_state=42
)

model.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/real_estate_model.pkl")

print("✅ Model trained & saved")
