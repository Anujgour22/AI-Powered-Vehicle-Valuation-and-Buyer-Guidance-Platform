# recommend.py
import joblib
import numpy as np
import pandas as pd

# Load trained model
best_model = joblib.load("best_model.pkl")

# Load original dataset (needed for recommendations)
car_data = pd.read_csv("used_cars.csv")

# Clean price column (remove $, commas) for comparison
car_data['price'] = car_data['price'].str.replace('[$,]', '', regex=True).astype(int)

# Example input (BMW 3 Series)
user_input = {
    "brand": "BMW",
    "model": "3 Series",
    "fuel_type": "Petrol",
    "engine": "2.0L I4",
    "transmission": "Automatic",
    "ext_col": "Black",
    "int_col": "Beige",
    "car_age": 5,         # e.g., year=2020
    "milage": 30000,
    "engine_size": 2.0,
    "accident": 0,
    "clean_title": 1
}

# Convert input to DataFrame
input_df = pd.DataFrame([user_input])

# Predict log(price) → back-transform
pred_log = best_model.predict(input_df)
predicted_price = np.expm1(pred_log)[0]

print(f"Predicted Price: ${predicted_price:,.2f}")

# -----------------------------
# Recommendation System
# -----------------------------
# Find closest cars from dataset
car_data['diff'] = abs(car_data['price'] - predicted_price)

# Get top 5 closest cars
top5 = car_data.nsmallest(5, 'diff')

print("\nRecommended Cars near predicted price:")
print(top5[['brand', 'model', 'model_year', 'milage', 'price']])
