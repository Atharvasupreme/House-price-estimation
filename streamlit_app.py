import streamlit as st
import sys
import os
import pandas as pd
import folium
import matplotlib.pyplot as plt
from streamlit_folium import st_folium

# -----------------------
# PATH SETUP
# -----------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(BASE_DIR, "src")
DATA_PATH = os.path.join(BASE_DIR, "data", "Pune house data.csv")
IMG_DIR = os.path.join(BASE_DIR, "images")

sys.path.append(SRC_PATH)

from predictor import HousePricePredictor

predictor = HousePricePredictor()

df = pd.read_csv(DATA_PATH)

# -----------------------
# LOCATION COORDINATES
# -----------------------

location_coords = {
    "Baner": (18.5590, 73.7868),
    "Wakad": (18.5995, 73.7637),
    "Hinjewadi": (18.5912, 73.7389),
    "Khadki": (18.5685, 73.8508),
    "Aundh": (18.5610, 73.8070),
    "Pimple Saudagar": (18.5945, 73.7872),
}

# -----------------------
# PAGE CONFIG
# -----------------------

st.set_page_config(
    page_title="Pune House AI",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 AI Based Pune House Price Prediction Dashboard")
st.write("Predict real estate prices using Machine Learning")

# -----------------------
# SIDEBAR INPUT FORM
# -----------------------

with st.sidebar:

    st.header("Enter Property Details")

    with st.form("prediction_form"):

        sqft = st.number_input("Total Square Feet", 300, 5000, value=1200)

        bath = st.number_input("Bathrooms", 1, 10, value=2)

        balcony = st.number_input("Balcony", 0, 5, value=1)

        bhk = st.number_input("BHK", 1, 6, value=2)

        location = st.selectbox(
            "Location",
            list(location_coords.keys())
        )

        submit = st.form_submit_button("Predict Price")

# -----------------------
# SESSION STATE
# -----------------------

if "price" not in st.session_state:
    st.session_state.price = None

if submit:
    st.session_state.price = predictor.predict(sqft, bath, balcony, bhk, location)

# -----------------------
# MAIN RESULTS
# -----------------------

if st.session_state.price is not None:

    price = st.session_state.price

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("💰 Estimated Property Price")
        st.metric("Price", f"₹ {round(price,2)} Lakhs")

        if price < 50:
            st.success("Budget Property")
        elif price < 100:
            st.info("Mid Range Property")
        else:
            st.warning("Luxury Property")

    with col2:

        st.subheader("🏡 Example House Type")

        try:

            if bhk == 1:
                st.image(os.path.join(IMG_DIR, "1bhk.jpg"), use_container_width=True)
            elif bhk == 2:
                st.image(os.path.join(IMG_DIR, "2bhk.jpg"), use_container_width=True)
            elif bhk == 3:
                st.image(os.path.join(IMG_DIR, "3bhk.jpg"), use_container_width=True)
            else:
                st.image(os.path.join(IMG_DIR, "luxury.jpg"), use_container_width=True)

        except:
            st.write("Add images inside /images folder")

    st.divider()

    # -----------------------
    # SIMILAR HOUSES
    # -----------------------

    st.subheader("🏘 Similar Houses")

    similar = df[
        (df["price"] > price - 10) &
        (df["price"] < price + 10)
    ]

    if not similar.empty:

        st.dataframe(
            similar[["site_location", "total_sqft", "bath", "price"]].head(5),
            use_container_width=True
        )

    else:
        st.write("No similar houses found")

    st.divider()

    # -----------------------
    # PROPERTY LOCATION MAP
    # -----------------------

    st.subheader("📍 Property Location")

    lat, lon = location_coords.get(location)

    property_map = folium.Map(
        location=[lat, lon],
        zoom_start=13,
        tiles="CartoDB positron"
    )

    folium.Marker(
        location=[lat, lon],
        icon=folium.Icon(color="red", icon="home"),
        popup=f"{location}<br>Estimated Price ₹{round(price,2)} Lakhs"
    ).add_to(property_map)

    st_folium(property_map, height=450, use_container_width=True)

    st.divider()

    # -----------------------
    # DYNAMIC AI HEATMAP
    # -----------------------

    st.subheader("🔥 AI Property Price Heatmap (Based on Your Inputs)")

    heatmap = folium.Map(
        location=[18.5590, 73.7868],
        zoom_start=12,
        tiles="CartoDB positron"
    )

    for loc, coords in location_coords.items():

        predicted_price = predictor.predict(
            sqft,
            bath,
            balcony,
            bhk,
            loc
        )

        if predicted_price < 50:
            color = "green"
        elif predicted_price < 100:
            color = "orange"
        else:
            color = "red"

        folium.CircleMarker(
            location=coords,
            radius=15,
            color=color,
            fill=True,
            fill_opacity=0.8,
            popup=f"{loc}<br>Predicted Price ₹{round(predicted_price,2)} Lakhs",
            tooltip=f"{loc}: ₹{round(predicted_price,2)}L"
        ).add_to(heatmap)

    st_folium(heatmap, height=500, use_container_width=True)

    st.write("🟢 Budget (< ₹50L)   🟠 Mid Range (₹50-100L)   🔴 Luxury (> ₹100L)")

    st.divider()

    # -----------------------
    # AI INVESTMENT ADVISOR
    # -----------------------

    st.subheader("📈 AI Investment Advisor")

    price_per_sqft = price * 100000 / sqft

    if price_per_sqft < 5000:
        st.success("🟢 Excellent Investment Opportunity")
    elif price_per_sqft < 8000:
        st.info("🟡 Moderate Investment Potential")
    else:
        st.warning("🔴 Expensive Area – Higher Risk")

    st.write(f"Estimated Price per Sqft: ₹ {round(price_per_sqft)}")

    st.divider()

    # -----------------------
    # PRICE TRENDS
    # -----------------------

    st.subheader("📊 Price Trends by Location")

    avg_prices = df.groupby("site_location")["price"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10,5))

    avg_prices.head(10).plot(kind="bar", ax=ax)

    ax.set_ylabel("Average Price (Lakhs)")
    ax.set_xlabel("Location")
    ax.set_title("Top Locations by Property Price")

    st.pyplot(fig)