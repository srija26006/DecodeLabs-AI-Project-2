
import streamlit as st
import joblib
import pandas as pd

# Load trained machine learning model
model = joblib.load("models/iris_knn_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# Application title
st.title("🌸 Iris Flower Classification")
st.write("Enter flower measurements to predict its species.")

# Input fields
st.subheader("Flower Measurements")

sepal_length = st.number_input(
    "Sepal Length (cm)", min_value=0.1, value=5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", min_value=0.1, value=3.5
)

petal_length = st.number_input(
    "Petal Length (cm)", min_value=0.1, value=1.4
)

petal_width = st.number_input(
    "Petal Width (cm)", min_value=0.1, value=0.2
)

# Prediction button
if st.button("Predict Flower Species"):

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)"
        ]
    )

    prediction = model.predict(input_data)

    species = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"Predicted Flower Species: {species[prediction[0]]}")
