# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

# -------------------------
# Load model & dataset
# -------------------------
model = joblib.load("best_model.pkl")
car_data = pd.read_csv("used_cars.csv")

# Clean dataset price again (for recommendation use)
car_data['price'] = car_data['price'].str.replace('[$,]', '', regex=True).astype(int)

# -------------------------
# Streamlit UI
# -------------------------
st.title("🚗 Used Car Price Predictor")
st.write("Enter car details below to predict its price")

# --- Inputs for prediction ---
brand = st.selectbox("Brand", car_data['brand'].unique())
model_name = st.selectbox("Model", car_data['model'].unique())
fuel_type = st.selectbox("Fuel Type", car_data['fuel_type'].fillna("Unknown").unique())
engine = st.selectbox("Engine", car_data['engine'].dropna().unique())
transmission = st.selectbox("Transmission", car_data['transmission'].unique())
ext_col = st.selectbox("Exterior Color", car_data['ext_col'].unique())
int_col = st.selectbox("Interior Color", car_data['int_col'].unique())

milage = st.number_input("Mileage (in miles)", min_value=0, value=50000, step=1000)
model_year = st.number_input("Model Year", min_value=1990, max_value=2025, value=2018, step=1)
accident = st.selectbox("Accident History", ["None", "Yes"])
clean_title = st.selectbox("Clean Title", ["Yes", "No"])

# --- Feature Engineering for input ---
car_age = 2025 - model_year
accident_flag = 0 if accident == "None" else 1
clean_title_flag = 1 if clean_title == "Yes" else 0

# Extract engine size
engine_size_match = re.search(r'([0-9.]+)L', str(engine))
engine_size = float(engine_size_match.group(1)) if engine_size_match else 0.0

# Create input dataframe
input_data = pd.DataFrame([{
    "brand": brand,
    "model": model_name,
    "fuel_type": fuel_type,
    "engine": engine,
    "transmission": transmission,
    "ext_col": ext_col,
    "int_col": int_col,
    "car_age": car_age,
    "milage": milage,
    "engine_size": engine_size,
    "accident": accident_flag,
    "clean_title": clean_title_flag
}])

# -------------------------
# Extra Recommendation Filters
# -------------------------
st.subheader("🔧 Recommendation Filters (Optional)")
rec_brand = st.selectbox("Filter by Brand", ["Any"] + list(car_data['brand'].unique()))
rec_fuel = st.selectbox("Filter by Fuel Type", ["Any"] + list(car_data['fuel_type'].fillna("Unknown").unique()))
rec_min_milage = st.number_input("Minimum Mileage", min_value=0, value=0, step=5000)

# -------------------------
# Prediction
# -------------------------
if st.button("🔮 Predict Price"):
    predicted_log_price = model.predict(input_data)[0]
    predicted_price = np.expm1(predicted_log_price)  # inverse of log1p
    st.success(f"Estimated Price: **${predicted_price:,.0f}**")

    # -------------------------
    # Recommendations
    # -------------------------
    st.subheader("Top 5 Similar Cars")

    filtered_data = car_data.copy()
    if rec_brand != "Any":
        filtered_data = filtered_data[filtered_data["brand"] == rec_brand]
    if rec_fuel != "Any":
        filtered_data = filtered_data[filtered_data["fuel_type"] == rec_fuel]
    if rec_min_milage > 0:
        filtered_data = filtered_data[filtered_data["milage"] >= rec_min_milage]

    # Find cars closest in price
    filtered_data["price_diff"] = abs(filtered_data["price"] - predicted_price)
    top5 = filtered_data.sort_values("price_diff").head(5)

    st.dataframe(top5)   # show all columns

