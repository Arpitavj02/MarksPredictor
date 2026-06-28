"""
app.py
-------
A simple web app (built using Streamlit) that lets a user enter how many
hours they studied, and predicts the marks they might score.

Run it with:
    streamlit run app.py
"""

import streamlit as st
import joblib
import pandas as pd

# Page setup
st.set_page_config(page_title="Student Marks Predictor", page_icon="📘", layout="centered")

# Load the trained model
model = joblib.load("model.pkl")

# ---- Header ----
st.title("📘 Student Marks Prediction")
st.write(
    "This tool predicts the marks a student is likely to score "
    "based on the number of hours they studied, using a Linear "
    "Regression model trained on sample data."
)

st.divider()

# ---- Input ----
hours = st.slider("How many hours did you study?", 0.0, 12.0, 4.0, step=0.5)

if st.button("Predict My Marks"):
    input_df = pd.DataFrame({"study_hours": [hours]})
    prediction = model.predict(input_df)[0]
    prediction = max(0, min(100, prediction))  # keep result between 0-100

    st.success(f"Predicted Marks: **{prediction:.1f} / 100**")

    if prediction >= 80:
        st.write("Great job! Keep up the consistent studying. 🎯")
    elif prediction >= 50:
        st.write("Decent score — a bit more study time could help. 📈")
    else:
        st.write("Try increasing your study hours for a better score. 📚")

st.divider()
st.caption("Built with Python, Pandas, and Scikit-learn | Linear Regression model")
