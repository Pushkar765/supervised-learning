import pandas as pd
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor

st.set_page_config(page_title="House Price Predictor")


@st.cache_resource
def train_model():
    # Same best model as the notebook: SVR with RBF kernel (C=10, gamma=0.01, epsilon=0.1)
    df = pd.read_csv("H_Prediction.csv")
    X = df.drop(columns=["property_id", "sale_date", "house_price_inr"])
    y = df["house_price_inr"]

    model = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=10, gamma=0.01, epsilon=0.1),
        ),
        transformer=StandardScaler(),
    )
    model.fit(X, y)
    return model, list(X.columns)


model, feature_names = train_model()

st.title("House Price Predictor")
st.write("Enter the property details to estimate its price in INR.")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=500, max_value=4000, value=1700)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=7, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=6, value=3)
    location = st.slider("Location score (1 to 10)", min_value=1.0, max_value=10.0, value=6.5, step=0.1)

with col2:
    age = st.number_input("Property age (years)", min_value=1, max_value=80, value=20)
    distance = st.number_input("Distance to city (km)", min_value=1.0, max_value=40.0, value=13.0, step=0.5)
    crime = st.number_input("Crime rate index", min_value=0.5, max_value=12.0, value=4.2, step=0.1)
    near_school = st.checkbox("Near school")
    near_metro = st.checkbox("Near metro")

if st.button("Predict price"):
    new_house = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location_score": location,
        "property_age": age,
        "distance_city_km": distance,
        "near_school": int(near_school),
        "near_metro": int(near_metro),
        "crime_rate_index": crime,
    }])[feature_names]

    price = model.predict(new_house)[0]

    st.success(f"Estimated price: ₹{price:,.0f}")
    st.caption(f"About ₹{price / 1e7:,.2f} crore")
