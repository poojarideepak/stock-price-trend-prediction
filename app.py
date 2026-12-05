
import streamlit as st
import pandas as pd
import joblib
import re

#page setup
st.set_page_config(page_title="Stock Price Prediction")
st.title("Stock Price Trend Prediction")
st.write("Fill the details to predict the stock trend.")
date = st.date_input("Stock Date")
#Load the saved model
@st.cache_resource
def load_files():
    model = joblib.load("C:/Users/Dell/Desktop/stock/app/stock_model.pkl")
    return model

model = load_files()

#for dataset
col1, col2 = st.columns(2)

with col1: #numericals
    open_price = st.number_input("Open Price", min_value=0.0, value=855.0)
    high = st.number_input("High Price", min_value=0.0, value=870.0)
    low = st.number_input("Low Price", min_value=0.0, value=845.0)

with col2:
    close = st.number_input("Close Price", min_value=0.0, value=865.0)
    volume = st.number_input("Volume", min_value=0, value=150000)
    date = st.date_input("Stock Date", key="stock_date")
# 4. Predict when the button is clicked

if st.button("Predict Stock Trend"):
    person = pd.DataFrame([{
    "Open": open_price,
    "High": high,
    "Low": low,
    "Close": close,
    "Volume": volume,
    "Day": date.day,
    "Month": date.month,
    "Year": date.year
}])

    row = person.reindex(columns=model.feature_names_in_)

    prediction = model.predict(row)[0]

    if prediction == 1:
        st.success("Predicted Stock Trend: UP 📈")
    else:
        st.error("Predicted Stock Trend: DOWN 📉")

#st.caption("BCA AI/ML Project")
