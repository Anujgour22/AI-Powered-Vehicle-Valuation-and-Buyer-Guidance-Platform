# predict.py
import joblib
import numpy as np
import pandas as pd

# Load trained model
best_model = joblib.load("best_model.pkl")

# Example test input (Toyota Corolla)
test_input = {
    "brand": "Toyota",
    "model": "Corolla",
    "fuel_type": "Petrol",
    "engine": "1.8L I4",
    "transmission": "Automatic",
    "ext_col": "White",
    "int_col": "Beige",
    "car_age": 7,           # if model year was 2018 → 2025-2018=7
    "milage": 45000,        # in miles
    "engine_size": 1.8,     # in Liters
    "accident": 0,          # 0 = no accident
    "clean_title": 1        # 1 = clean, 0 = salvage
}

# Convert dict → DataFrame (single row)
input_df = pd.DataFrame([test_input])

# Predict (model outputs log(price))
pred_log = best_model.predict(input_df)
predicted_price = np.expm1(pred_log)  # back-transform to original price

print(f"Predicted Car Price: ${predicted_price[0]:,.2f}")
