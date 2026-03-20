import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Title
st.title("🌍 Life Expectancy Prediction App")
st.markdown("Predict life expectancy using socio-economic and health factors.")

# Upload dataset
uploaded_file = st.file_uploader("Upload Life Expectancy CSV Dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # Rename columns if needed (for Kaggle dataset compatibility)
    df.columns = df.columns.str.strip()

    # Handle missing values
    st.subheader("🔍 Missing Values")
    st.write(df.isnull().sum())

    df = df.fillna(df.mean(numeric_only=True))

    # Select features
    features = ['Adult Mortality', 'Alcohol', 'GDP', 'Schooling', 'HIV/AIDS']
    target = 'Life expectancy'

    # Drop rows with missing target
    df = df.dropna(subset=[target])

    X = df[features]
    y = df[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.subheader("📈 Model Evaluation")
    st.write(f"**Mean Squared Error:** {mse:.2f}")
    st.write(f"**R² Score:** {r2:.2f}")

    # Coefficients
    st.subheader("📊 Feature Importance (Coefficients)")
    coef_df = pd.DataFrame({
        'Feature': features,
        'Coefficient': model.coef_
    })
    st.write(coef_df)

    # Scatter plot (Actual vs Predicted)
    st.subheader("📉 Actual vs Predicted")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred)
    ax.set_xlabel("Actual Life Expectancy")
    ax.set_ylabel("Predicted Life Expectancy")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

    # User input prediction
    st.subheader("🔮 Predict Life Expectancy")

    adult_mortality = st.number_input("Adult Mortality", value=200.0)
    alcohol = st.number_input("Alcohol Consumption", value=5.0)
    gdp = st.number_input("GDP", value=5000.0)
    schooling = st.number_input("Schooling", value=10.0)
    hiv = st.number_input("HIV/AIDS", value=0.1)

    if st.button("Predict"):
        input_data = np.array([[adult_mortality, alcohol, gdp, schooling, hiv]])
        prediction = model.predict(input_data)[0]
        st.success(f"🌟 Predicted Life Expectancy: {prediction:.2f} years")

else:
    st.info("Please upload a CSV file to proceed.")
