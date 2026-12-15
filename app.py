
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* GLOBAL DARK THEME */

.stApp {
    background-color: #171717;
    color: #f8fafc;
}

[data-testid="stAppViewContainer"] {
    background-color: #171717;
}

[data-testid="stHeader"] {
    background-color: rgba(23, 23, 23, 0.95);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* HEADER */

.hero {
    background: linear-gradient(120deg, #172554, #2563eb);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 0;
}

/* SECTION HEADINGS */

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin-top: 20px;
    margin-bottom: 15px;
}

h1, h2, h3, h4, p, label {
    color: #f1f5f9;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background-color: #262626 !important;
    border: 1px solid #404040 !important;
    padding: 20px !important;
    border-radius: 14px !important;
}

/* Metric labels */

div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #cbd5e1 !important;
    opacity: 1 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

/* Metric values */

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* Metric delta */

div[data-testid="stMetricDelta"] {
    color: #93c5fd !important;
}

/* PREDICTION RESULT CARDS */

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 15px;
    margin-bottom: 20px;
}

.result-churn {
    background-color: #fee2e2;
    border: 1px solid #fecaca;
    color: #991b1b;
}

.result-stay {
    background-color: #dcfce7;
    border: 1px solid #bbf7d0;
    color: #166534;
}

.result-card h2 {
    margin-bottom: 8px;
}

.result-card p {
    color: inherit !important;
}

/* EXPANDER AND DATAFRAME */

div[data-testid="stExpander"] {
    border: 1px solid #404040;
    border-radius: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #404040;
    border-radius: 10px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9ca3af;
    padding-top: 35px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/logistic_regression_tuned.joblib")


model = load_model()


# --------------------------------------------------
# 4. HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>📊 Customer Churn Prediction</h1>
    <p>
        Analyze customer information and predict the likelihood
        of customer churn using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. CUSTOMER INPUT FORM
# --------------------------------------------------

with st.form("customer_form"):

    st.markdown(
        '<div class="section-title">👤 Customer Information</div>',
        unsafe_allow_html=True
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    st.divider()

    # CUSTOMER DEMOGRAPHICS

    st.markdown(
        '<div class="section-title">🧑 Customer Demographics</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

    with col2:
        partner = st.selectbox(
            "Partner",
            ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

    st.divider()

    # PHONE AND INTERNET SERVICES

    st.markdown(
        '<div class="section-title">🌐 Phone & Internet Services</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    # ACCOUNT AND BILLING

    st.markdown(
        '<div class="section-title">💳 Account & Billing</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0,
            step=10.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# 6. FEATURE ENGINEERING
# --------------------------------------------------

if submitted:

    # Tenure Group

    tenure_group = pd.cut(
        [tenure],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "New",
            "Early-stage",
            "Mid-term",
            "Long-term"
        ]
    )[0]

    # Monthly Charges Group

    monthly_charges_group = pd.cut(
        [monthly_charges],
        bins=[
            -float("inf"),
            35.50,
            89.85,
            float("inf")
        ],
        labels=["Low", "Medium", "High"]
    )[0]

    # Service Count

    service_values = [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies
    ]

    service_count = sum(
        value == "Yes" for value in service_values
    )


    # --------------------------------------------------
    # 7. PREPARE INPUT DATA
    # --------------------------------------------------

    input_data = pd.DataFrame({

        "gender": [gender],

        "SeniorCitizen": [
            1 if senior_citizen == "Yes" else 0
        ],

        "Partner": [
            1 if partner == "Yes" else 0
        ],

        "Dependents": [
            1 if dependents == "Yes" else 0
        ],

        "tenure": [tenure],

        "PhoneService": [
            1 if phone_service == "Yes" else 0
        ],

        "MultipleLines": [multiple_lines],

        "InternetService": [internet_service],

        "OnlineSecurity": [online_security],

        "OnlineBackup": [online_backup],

        "DeviceProtection": [device_protection],

        "TechSupport": [tech_support],

        "StreamingTV": [streaming_tv],

        "StreamingMovies": [streaming_movies],

        "Contract": [contract],

        "PaperlessBilling": [
            1 if paperless_billing == "Yes" else 0
        ],

        "PaymentMethod": [payment_method],

        "MonthlyCharges": [monthly_charges],

        "TotalCharges": [total_charges],

        "TenureGroup": [tenure_group],

        "MonthlyChargesGroup": [monthly_charges_group],

        "ServiceCount": [service_count]

    })


    # --------------------------------------------------
    # 8. CALCULATED FEATURES
    # --------------------------------------------------

    st.divider()

    st.subheader("📈 Customer Profile Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Tenure Group",
        str(tenure_group)
    )

    col2.metric(
        "Monthly Charges Group",
        str(monthly_charges_group)
    )

    col3.metric(
        "Service Count",
        service_count
    )


    # --------------------------------------------------
    # 9. CUSTOMER INFORMATION PREVIEW
    # --------------------------------------------------

    with st.expander("👁️ View Customer Information"):

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )


    # --------------------------------------------------
    # 10. PREDICTION
    # --------------------------------------------------

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    churn_index = list(model.classes_).index(1)

    churn_probability = probabilities[churn_index]

    stay_probability = 1 - churn_probability


    # --------------------------------------------------
    # 11. DISPLAY PREDICTION RESULT
    # --------------------------------------------------

    st.divider()

    st.subheader("🎯 Churn Prediction Result")

    if prediction == 1:

        st.markdown("""
        <div class="result-card result-churn">
            <h2>⚠️ Customer Likely to Churn</h2>
            <p>
                The model predicts that this customer may leave the service.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card result-stay">
            <h2>✅ Customer Likely to Stay</h2>
            <p>
                The model predicts that this customer is likely to remain.
            </p>
        </div>
        """, unsafe_allow_html=True)


    # --------------------------------------------------
    # 12. PROBABILITY METRICS
    # --------------------------------------------------

    st.markdown("### Probability Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Stay Probability",
            f"{stay_probability * 100:.2f}%"
        )

    st.write("Churn Probability")

    st.progress(float(churn_probability))


    # --------------------------------------------------
    # 13. FOOTER
    # --------------------------------------------------

    st.caption(
        "Prediction generated using the trained Logistic Regression model."
    )


# --------------------------------------------------
# 14. PAGE FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Customer Churn Prediction System | Machine Learning Project
</div>
""", unsafe_allow_html=True)
