import streamlit as st
import pandas as pd
import joblib

st.title("Rick ML")
st.caption("California Housing Prediction")
st.caption("Educational model using historical housing data.")

@st.cache_resource
def load_model():
    return joblib.load("housing_pipeline.joblib")

model = load_model()

defaults = {
    "longitude": -122.25,
    "latitude": 37.85,
    "housing_median_age": 25,
    "total_rooms": 2000,
    "total_bedrooms": 400,
    "population": 1000,
    "households": 350,
    "median_income": 4.5
}

values = {}

for feature, default in defaults.items():
    values[feature] = st.number_input(
        feature.replace("_", " ").title(),
        value=float(default)
    )

values["ocean_proximity"] = st.selectbox(
    "Ocean Proximity",
    ["INLAND", "NEAR BAY", "NEAR OCEAN", "<1H OCEAN", "ISLAND"]
)

if st.button("Predict Price"):
    inputs = pd.DataFrame([values])
    prediction = model.predict(inputs)[0]

    st.metric("Predicted Median Housing Value",
              f"${prediction:,.2f}")

st.subheader("Feature Importance")

names = model.named_steps["preprocessing"].get_feature_names_out()
scores = model.named_steps["model"].feature_importances_

st.bar_chart(pd.Series(scores, index=names))