
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Project title
st.title("Smart Student Performance Predictor")

st.write(
    "Predict student scores based on study hours."
)

# Sample dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Scores": [20, 25, 35, 40, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

# Prepare data
X = df[["Study_Hours"]]
y = df["Scores"]

# Train model
model = LinearRegression()
model.fit(X, y)

# User input
hours = st.slider(
    "Select your daily study hours",
    1, 12, 5
)

# Prediction
if st.button("Predict My Score"):

    new_data = pd.DataFrame({
        "Study_Hours": [hours]
    })

    prediction = model.predict(new_data)[0]

    st.success(
        f"Predicted Score: {prediction:.2f}"
    )

    # Study suggestions
    if hours < 4:
        st.info(
            "Suggestion: Try maintaining a regular study routine."
        )
    elif hours < 8:
        st.info(
            "Suggestion: Keep practising and revise your topics."
        )
    else:
        st.info(
            "Suggestion: Maintain a balanced study routine "
            "with sufficient breaks."
        )

# Show dataset
st.subheader("Training Dataset")
st.dataframe(df)

st.subheader("Model Information")
st.write("Algorithm: Linear Regression")
