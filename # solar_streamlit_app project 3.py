# solar_streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

st.set_page_config(page_title="Solar Power Generation", layout="wide")

st.title("Solar Power Generation Prediction (Linear Regression)")

# ------------------------
# File Upload
# ------------------------
uploaded_file = st.file_uploader(r"C:\Users\mouni\Downloads\solarpowergeneration.csv", type=["csv"])
if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()  # Remove extra spaces

    # Show dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Show all column names
    st.write("Column names:", df.columns.tolist())

    # Auto-detect target column
    target_candidates = [col for col in df.columns if "power" in col.lower()]
    if not target_candidates:
        st.error("No column found containing 'power'. Please check your dataset.")
        st.stop()
    target_col = target_candidates[0]
    st.write(f"Using target column: **{target_col}**")

    # ------------------------
    # EDA Section
    # ------------------------
    st.subheader("Dataset Summary")
    st.write(f"Shape: {df.shape}")
    st.write(df.describe())

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

    # ------------------------
    # Handle Missing Values
    # ------------------------
    for col in df.columns:
        if df[col].dtype in ["float64", "int64"]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # ------------------------
    # Model Training
    # ------------------------
    st.subheader("Model Training")

    X = df.drop(target_col, axis=1)  # Features
    y = df[target_col]               # Target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Model performance
    st.write("**Model Performance:**")
    st.write(f"R² Score: {r2_score(y_test, y_pred):.3f}")
    st.write(f"MAE: {mean_absolute_error(y_test, y_pred):.3f}")
    st.write(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

    # Save model
    joblib.dump(model, "solar_model.pkl")

    # ------------------------
    # Prediction Section
    # ------------------------
    st.subheader("Predict Power Generation")

    distance_to_solar_noon = st.number_input("Distance to Solar Noon (radians)", min_value=0.0, step=0.01)
    temperature = st.number_input("Temperature (°C)", step=0.1)
    wind_direction = st.number_input("Wind Direction (°)", min_value=0.0, max_value=360.0, step=1.0)
    wind_speed = st.number_input("Wind Speed (m/s)", min_value=0.0, step=0.1)
    sky_cover = st.slider("Sky Cover (0: clear, 4: covered)", min_value=0, max_value=4, step=1)
    visibility = st.number_input("Visibility (km)", min_value=0.0, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, step=0.1)
    average_wind_speed = st.number_input("Average Wind Speed (m/s)", min_value=0.0, step=0.1)
    average_pressure = st.number_input("Average Pressure (inHg)", min_value=0.0, step=0.1)

    if st.button("Predict Power Generated"):
        input_data = np.array([[distance_to_solar_noon, temperature, wind_direction, wind_speed,
                                 sky_cover, visibility, humidity, average_wind_speed, average_pressure]])
        prediction = model.predict(input_data)
        st.success(f"Predicted Power Generated: {prediction[0]:,.2f} Joules (per 3 hours)")

else:
    st.info("Please upload a CSV file to start.")
