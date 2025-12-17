import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data/india_housing_prices.csv")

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

# Create a proper copy (FIX)
X = df.loc[:, features].copy()
y = df["Price_in_Lakhs"]

# Convert Parking to numeric
X.loc[:, "Parking_Space"] = X["Parking_Space"].map({"Yes": 1, "No": 0})

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "models/real_estate_model.pkl")

print("✅ Lightweight model trained & saved successfully")
