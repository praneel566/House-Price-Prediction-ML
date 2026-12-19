
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- DESIGN ----------------


st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f5f7fb;
    color: #172554;
}

/* Main page text */
[data-testid="stMain"] {
    color: #172554 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label {
    color: #172554 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #172554 !important;
}

/* Buttons */
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/house_price_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/cleaned_house_data.csv")

@st.cache_data
def load_metrics():
    with open("models/model_metrics.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_predictions():
    return pd.read_csv("dataset/test_predictions.csv")

model = load_model()
df = load_data()
metrics = load_metrics()
predictions_df = load_predictions()

# ---------------- HELPER FUNCTIONS ----------------

def format_price(price):
    if price >= 100:
        return f"₹ {price / 100:.2f} Crores"
    return f"₹ {price:.2f} Lakhs"

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏠 House Price AI")
st.sidebar.caption("Machine Learning Project")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Predict Price",
        "Model Performance",
        "Dataset Analysis",
        "Prediction History"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Built using Python & Streamlit")

# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🏠 House Price Prediction")
    st.write("Smart property price estimation using Machine Learning.")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", f"{len(df):,}")
    c2.metric("Locations", df["location"].nunique())
    c3.metric("Median Price", format_price(df["price"].median()))
    c4.metric(
        "Model R² Score",
        f"{metrics['Models'][metrics['Best Model']]['R2 Score'] * 100:.2f}%"
    )

    st.divider()

    st.subheader("Welcome to Your Prediction Dashboard")

    st.write("""
    This project predicts residential property prices in Hyderabad
    using Machine Learning.

    **Features used by the model:**
    - Number of bedrooms
    - Property type
    - Location
    - Area in square feet

    **Available sections:**
    - Predict property prices.
    - Compare machine learning models.
    - Explore the housing dataset.
    - View your prediction history.
    """)

    st.success(
        f"Selected Machine Learning Model: {metrics['Best Model']}"
    )

# ==================================================
# PREDICT PRICE
# ==================================================

elif page == "Predict Price":

    st.title("🏡 Predict House Price")
    st.write("Enter the property details below.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        bedrooms = st.selectbox(
            "Number of Bedrooms",
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        )

        property_type = st.selectbox(
            "Property Type",
            sorted(df["property_type"].unique())
        )

    with col2:
        area = st.number_input(
            "Area (Square Feet)",
            min_value=100,
            max_value=10000,
            value=1200,
            step=100
        )

        location = st.selectbox(
            "Select Location",
            sorted(df["location"].unique())
        )

    if st.button("🔍 Predict House Price", use_container_width=True):

        input_data = pd.DataFrame([{
            "bedrooms": bedrooms,
            "property_type": property_type,
            "location": location,
            "area": area
        }])

        prediction = float(model.predict(input_data)[0])

        if prediction > 0:

            st.success("Prediction completed successfully!")

            st.subheader("Estimated Property Price")

            st.markdown(
                f"<h1 style='color:#15803d'>{format_price(prediction)}</h1>",
                unsafe_allow_html=True
            )

            st.write(f"**Bedrooms:** {bedrooms} BHK")
            st.write(f"**Property Type:** {property_type}")
            st.write(f"**Area:** {area:,} sq. ft.")
            st.write(f"**Location:** {location}")

            st.session_state.history.append({
                "Bedrooms": bedrooms,
                "Property Type": property_type,
                "Area": area,
                "Location": location,
                "Price": round(prediction, 2),
                "Formatted Price": format_price(prediction)
            })

        else:
            st.warning("Unable to generate a positive price.")

# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write("Evaluation on the held-out test dataset.")
    st.divider()

    best_name = metrics["Best Model"]
    best = metrics["Models"][best_name]

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{best['MAE']:.2f} Lakhs")
    c2.metric("RMSE", f"{best['RMSE']:.2f} Lakhs")
    c3.metric("R² Score", f"{best['R2 Score'] * 100:.2f}%")

    st.success(f"Best Model: {best_name}")

    st.subheader("Model Comparison")

    comparison = pd.DataFrame(metrics["Models"]).T
    comparison.index.name = "Model"
    comparison = comparison.reset_index()

    st.dataframe(comparison, use_container_width=True)

    st.caption("Lower MAE and RMSE are better. Higher R² is better.")

    st.divider()

    st.subheader("Model Comparison Chart")

    chart_metric = st.selectbox(
        "Choose Metric",
        ["MAE", "RMSE", "R2 Score"]
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(
        data=comparison,
        x="Model",
        y=chart_metric,
        ax=ax
    )

    ax.set_title(f"Model Comparison - {chart_metric}")
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=predictions_df,
        x="Actual Price",
        y="Predicted Price",
        alpha=0.7,
        ax=ax
    )

    # Reference line
    maximum = max(
        predictions_df["Actual Price"].max(),
        predictions_df["Predicted Price"].max()
    )

    ax.plot([0, maximum], [0, maximum], "r--")

    ax.set_title("Actual vs Predicted House Prices")
    ax.set_xlabel("Actual Price (Lakhs)")
    ax.set_ylabel("Predicted Price (Lakhs)")

    st.pyplot(fig)
    plt.close(fig)

# ==================================================
# DATASET ANALYSIS
# ==================================================

elif page == "Dataset Analysis":

    st.title("📈 Dataset Analysis")
    st.write("Explore the cleaned residential property dataset.")
    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Properties", f"{len(df):,}")
    c2.metric("Locations", df["location"].nunique())
    c3.metric("Property Types", df["property_type"].nunique())

    st.subheader("Dataset Preview")

    st.dataframe(
        df[["bedrooms", "property_type", "location", "area", "price"]].head(20),
        use_container_width=True
    )

    st.divider()

    st.subheader("Price Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.histplot(
        df["price"],
        bins=40,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("House Price (Lakhs)")
    ax.set_ylabel("Number of Properties")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Area vs House Price")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.scatterplot(
        data=df.sample(min(1000, len(df)), random_state=42),
        x="area",
        y="price",
        ax=ax
    )

    ax.set_xlabel("Area (Square Feet)")
    ax.set_ylabel("Price (Lakhs)")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Top 10 Locations by Average Price")

    location_prices = (
        df.groupby("location")["price"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    location_prices.plot(kind="barh", ax=ax)

    ax.set_xlabel("Average Price (Lakhs)")
    ax.set_ylabel("Location")

    st.pyplot(fig)
    plt.close(fig)

# ==================================================
# PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("📋 Prediction History")
    st.write("Your predictions during this application session.")
    st.divider()

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.metric("Total Predictions", len(history_df))

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No predictions yet. Visit Predict Price to get started.")

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>House Price Prediction | Machine Learning Mini Project</center>",
    unsafe_allow_html=True
)
