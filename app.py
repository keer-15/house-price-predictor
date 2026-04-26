import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page config
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Title
st.title("🏠 House Price Prediction App")
st.markdown("Predict house prices using **Linear Regression** and **KNN Regression**")
st.markdown("---")

# Load and train model
@st.cache_resource
def load_and_train():
    df = pd.read_csv("house_price_regression_dataset.csv")

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Remove outliers using IQR
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    df = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]

    # Log transform target
    df["House_Price"] = np.log(df["House_Price"])

    X = df.drop("House_Price", axis=1)
    y = df["House_Price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)

    return lr, knn, scaler, X_test_scaled, y_test

lr, knn, scaler, X_test_scaled, y_test = load_and_train()

# Sidebar inputs
st.sidebar.header("📋 Enter House Details")

square_footage = st.sidebar.slider("Square Footage", 500, 6000, 2000)
num_bedrooms = st.sidebar.selectbox("Number of Bedrooms", [1, 2, 3, 4, 5])
num_bathrooms = st.sidebar.selectbox("Number of Bathrooms", [1, 2, 3, 4])
year_built = st.sidebar.slider("Year Built", 1950, 2024, 2000)
lot_size = st.sidebar.slider("Lot Size (acres)", 0.1, 10.0, 2.0)
garage_size = st.sidebar.selectbox("Garage Size", [0, 1, 2, 3])
neighborhood_quality = st.sidebar.slider("Neighborhood Quality (1-10)", 1, 10, 5)

model_choice = st.sidebar.radio("Choose Model", ["Linear Regression", "KNN Regression"])

# Predict button
if st.sidebar.button("🔮 Predict Price"):
    input_data = np.array([[square_footage, num_bedrooms, num_bathrooms,
                            year_built, lot_size, garage_size, neighborhood_quality]])
    input_scaled = scaler.transform(input_data)

    if model_choice == "Linear Regression":
        prediction = lr.predict(input_scaled)[0]
    else:
        prediction = knn.predict(input_scaled)[0]

    predicted_price = np.exp(prediction)

    st.success(f"### 🏷️ Predicted House Price: ₹ {predicted_price:,.2f}")
    st.balloons()

# Model Performance
st.markdown("## 📊 Model Performance")

col1, col2 = st.columns(2)

y_pred_lr = lr.predict(X_test_scaled)
y_pred_knn = knn.predict(X_test_scaled)

with col1:
    st.markdown("### 📈 Linear Regression")
    r2_lr = r2_score(y_test, y_pred_lr)
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    st.metric("R2 Score", f"{r2_lr:.4f}")
    st.metric("MAE", f"{mae_lr:.4f}")
    st.metric("RMSE", f"{rmse_lr:.4f}")

with col2:
    st.markdown("### 📈 KNN Regression")
    r2_knn = r2_score(y_test, y_pred_knn)
    mae_knn = mean_absolute_error(y_test, y_pred_knn)
    rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))
    st.metric("R2 Score", f"{r2_knn:.4f}")
    st.metric("MAE", f"{mae_knn:.4f}")
    st.metric("RMSE", f"{rmse_knn:.4f}")

st.markdown("---")
st.markdown("Made with ❤️ using Streamlit")
