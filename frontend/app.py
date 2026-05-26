import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# ---------------------------------------------------
# LOAD CSS
# ---------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

css_path = os.path.join(
    BASE_DIR,
    "style.css"
)

def load_css(file_path):

    with open(file_path) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css(css_path)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

data_path = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "data",
        "processed",
        "cleaned_car_price.csv"
    )
)

df = pd.read_csv(data_path)

# ---------------------------------------------------
# LOAD MODEL & SCALER
# ---------------------------------------------------

model_path = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "models",
        "knn_model.pkl"
    )
)

scaler_path = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "models",
        "scaler.pkl"
    )
)

model = joblib.load(model_path)

scaler = joblib.load(scaler_path)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown("""
<div class="header">

<h1>🚗 Car Price Prediction</h1>

<p>
Predict Car Price using KNN Regressor
</p>

</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    year = st.slider(
        "Year",
        int(df["Year"].min()),
        int(df["Year"].max()),
        2020
    )

    engine_size = st.slider(
        "Engine Size",
        float(df["Engine_Size"].min()),
        float(df["Engine_Size"].max()),
        2.0
    )

    mileage = st.slider(
        "Mileage",
        int(df["Mileage"].min()),
        int(df["Mileage"].max()),
        50000
    )

with col2:

    doors = st.slider(
        "Doors",
        int(df["Doors"].min()),
        int(df["Doors"].max()),
        4
    )

    owner_count = st.slider(
        "Owner Count",
        int(df["Owner_Count"].min()),
        int(df["Owner_Count"].max()),
        1
    )

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# SIMPLE GRAPH
# ---------------------------------------------------

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("Mileage vs Price")

fig, ax = plt.subplots(figsize=(5,3))

ax.scatter(
    df["Mileage"],
    df["Price"],
    alpha=0.5
)

ax.set_xlabel("Mileage")
ax.set_ylabel("Price")

st.pyplot(fig)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Price"):

    input_data = np.array([
        [
            year,
            engine_size,
            mileage,
            doors,
            owner_count
        ]
    ])

    input_scaled = scaler.transform(
        input_data
    )

    prediction = model.predict(
        input_scaled
    )[0]

    st.markdown(f"""
    <div class="prediction-box">

    Predicted Car Price

    <br><br>

    ${prediction:,.2f}

    </div>
    """, unsafe_allow_html=True)