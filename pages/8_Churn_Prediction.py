
import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.customer_insights import (
    get_customer_risk,
    get_retention_recommendations
)

st.set_page_config(
    page_title="Churn Prediction | ChurnWatch",
    page_icon="🔮",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.caption("Customer profile and preliminary churn risk assessment")

try:
    df = load_data(source="mysql")
except Exception as e:
    st.error(f"Unable to load customer data: {e}")
    st.stop()

st.subheader("Select Customer")

customer_ids = df["customerID"].astype(str).tolist()

selected_id = st.selectbox(
    "Choose Customer ID",
    customer_ids
)

customer = df[
    df["customerID"].astype(str) == selected_id
].iloc[0]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Tenure", f"{customer['tenure']} months")

with col2:
    st.metric("Monthly Charges", f"${customer['MonthlyCharges']:.2f}")

with col3:
    st.metric("Contract", str(customer["Contract"]))

st.divider()

st.subheader("Customer Profile")

profile_columns = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling"
]

profile = {
    column: customer[column]
    for column in profile_columns
    if column in customer.index
}

st.dataframe(
    pd.DataFrame(
        profile.items(),
        columns=["Attribute", "Value"]
    ),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Existing Churn Status")

if str(customer["Churn"]).lower() == "yes":
    st.error("This customer has already churned.")
else:
    st.success("This customer is currently retained.")

st.info(
    "ML probability prediction will be integrated after "
    "the model training environment is resolved."
)

st.divider()

st.header("Manual Customer Risk Assessment")
st.write("Enter customer details to assess potential churn risk.")

with st.form("manual_risk_form"):

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=1000.0,
            value=70.0
        )

        contract = st.selectbox(
            "Contract",
            sorted(df["Contract"].dropna().unique())
        )

        payment_method = st.selectbox(
            "Payment Method",
            sorted(df["PaymentMethod"].dropna().unique())
        )

    with col2:
        internet_service = st.selectbox(
            "Internet Service",
            sorted(df["InternetService"].dropna().unique())
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

    submitted = st.form_submit_button(
        "Analyze Customer Risk",
        use_container_width=True
    )

if submitted:

    manual_customer = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "InternetService": internet_service,
        "Partner": partner,
        "Dependents": dependents
    }

    st.subheader("Risk Assessment Results")

    risk_result = get_customer_risk(manual_customer)
    recommendations = get_retention_recommendations(manual_customer)

    st.write("**Risk Assessment:**")
    st.write(risk_result)

    st.write("**Retention Recommendations:**")
    st.write(recommendations)

    st.caption(
        "This is a rule-based assessment, not an ML-generated "
        "churn probability."
    )
