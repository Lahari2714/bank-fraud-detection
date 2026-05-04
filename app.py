import streamlit as st
import pickle
import numpy as np

# load model
model = pickle.load(open("model.pkl", "rb"))

st.title("💳 Bank Fraud Detection")

st.write("Enter transaction details")

features = []

# Time
time = st.number_input("Time", value=0.0)
features.append(time)

# V1 to V28
for i in range(1, 29):
    value = st.number_input(f"V{i}", value=0.0)
    features.append(value)

# Amount
amount = st.number_input("Amount", value=0.0)
features.append(amount)
if st.button("Check Fraud"):
    data = np.array([features])

    prediction = model.predict(data)
    prob = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ Fraud Detected! Risk Score: {prob:.2f}")
    else:
        st.success(f"✅ Safe Transaction. Risk Score: {prob:.2f}")