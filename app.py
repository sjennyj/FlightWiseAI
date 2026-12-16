import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path

st.set_page_config(
    page_title="FlightWise AI",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Professional dashboard styling
st.markdown("""
<style>
    .stApp {
        background-color: #F4F8FC;
        color: #142B49;
    }
    h1, h2, h3 {
        color: #123B66;
    }
    div.stButton > button {
        background-color: #1261A0;
        color: white;
        border-radius: 10px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open(BASE_DIR / "dfw_delay_model.pkl", "rb") as file:
        saved_model = pickle.load(file)

    with open(
        BASE_DIR / "dfw_destination_mapping.json", "r"
    ) as file:
        destination_mapping = json.load(file)

    return (
        saved_model["model"],
        saved_model["poly_features"],
        destination_mapping
    )


try:
    model, poly_features, destination_mapping = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


def predict_delay(airport):
    destination_code = destination_mapping[airport]
    model_input = np.array([[destination_code]])
    transformed = poly_features.transform(model_input)
    prediction = model.predict(transformed)
    return float(prediction[0])


def delay_category(minutes):
    if minutes < 15:
        return "🟢 Lower estimated delay"
    elif minutes < 30:
        return "🟡 Moderate estimated delay"
    return "🔴 Higher estimated delay"


# Header
st.title("✈️ FlightWise AI")
st.subheader("Intelligent Flight Delay Analytics")

st.write(
    "Explore machine learning estimates of average departure "
    "delays for flights departing Dallas/Fort Worth "
    "International Airport."
)

st.info(
    "Predictions are based on destination airport only. "
    "They are not live flight forecasts."
)

st.divider()

# Main prediction section
st.header("🛫 Flight Delay Predictor")

col1, col2 = st.columns(2)

with col1:
    st.text_input(
        "Departure Airport",
        value="DFW",
        disabled=True
    )

    departure_time = st.time_input("Departure Time")

with col2:
    destination = st.selectbox(
        "Destination Airport",
        sorted(destination_mapping.keys())
    )

    arrival_time = st.time_input("Arrival Time")

if st.button("🔮 Predict Flight Delay", type="primary"):
    try:
        prediction = predict_delay(destination)

        st.metric(
            "Estimated Average Departure Delay",
            f"{prediction:.2f} minutes"
        )

        st.success(delay_category(prediction))

        st.write(f"**Route:** DFW → {destination}")

        st.caption(
            "Departure and arrival times are shown for "
            "reference but are not used by the model."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")

st.divider()

# Route comparison
st.header("🔍 Compare Two Flight Routes")

col1, col2 = st.columns(2)

airports = sorted(destination_mapping.keys())

with col1:
    airport_a = st.selectbox(
        "First Destination",
        airports,
        key="airport_a"
    )

with col2:
    airport_b = st.selectbox(
        "Second Destination",
        airports,
        index=min(1, len(airports) - 1),
        key="airport_b"
    )

if st.button("Compare Routes"):
    try:
        delay_a = predict_delay(airport_a)
        delay_b = predict_delay(airport_b)

        comparison = pd.DataFrame({
            "Destination": [airport_a, airport_b],
            "Predicted Delay (minutes)": [delay_a, delay_b]
        })

        st.bar_chart(
            comparison.set_index("Destination")
        )

        st.dataframe(comparison, hide_index=True)

        difference = abs(delay_a - delay_b)

        st.write(
            f"Difference in predicted average delays: "
            f"**{difference:.2f} minutes**"
        )

    except Exception as error:
        st.error(f"Comparison error: {error}")

st.divider()

# Destination analytics
st.header("📊 Destination Delay Analytics")

if st.button("Analyze All Destinations"):
    try:
        results = []

        for airport in airports:
            delay = predict_delay(airport)

            results.append({
                "Destination": airport,
                "Predicted Delay (minutes)": delay
            })

        analytics = pd.DataFrame(results)

        analytics = analytics.sort_values(
            "Predicted Delay (minutes)",
            ascending=False
        )

        st.bar_chart(
            analytics.set_index("Destination")
        )

        st.dataframe(
            analytics,
            hide_index=True
        )

    except Exception as error:
        st.error(f"Analytics error: {error}")

st.divider()

# About
st.header("💡 About FlightWise AI")

st.write(
    "FlightWise AI is an educational machine learning "
    "application that explores estimated average "
    "departure delays from DFW Airport."
)

st.write(
    "The application uses a trained regression model "
    "to generate destination-based delay estimates."
)

st.warning(
    "Model limitations: Predictions use destination "
    "airport only. They do not account for weather, "
    "aircraft status, flight schedules, or real-time "
    "operational conditions."
)

st.caption(
    "FlightWise AI | Built with Python, Streamlit, "
    "NumPy, Pandas, and Scikit-learn"
)