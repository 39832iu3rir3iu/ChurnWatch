
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.customer_insights import (
    get_customer_risk,
    get_retention_recommendations
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Profile | ChurnWatch",
    page_icon="👤",
    layout="wide"
)

st.title("Customer Search & Profile")
st.caption(
    "Explore individual customer information, churn status, "
    "risk assessment and retention opportunities."
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def get_customer_data():
    return load_data(source="mysql")


try:
    df = get_customer_data()

    if df.empty:
        st.warning("No customer data available.")
        st.stop()

    required_columns = [
        "customerID", "gender", "SeniorCitizen",
        "Partner", "Dependents", "tenure",
        "PhoneService", "InternetService",
        "Contract", "PaymentMethod",
        "PaperlessBilling", "MonthlyCharges",
        "TotalCharges", "Churn"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    # --------------------------------------------------
    # CUSTOMER SEARCH
    # --------------------------------------------------

    st.subheader("Search Customer")

    search_col, info_col = st.columns([2, 1])

    customer_ids = sorted(
        df["customerID"].dropna().astype(str).unique()
    )

    with search_col:
        selected_id = st.selectbox(
            "Select Customer ID",
            customer_ids
        )

    customer_data = df[
        df["customerID"].astype(str) == selected_id
    ]

    if customer_data.empty:
        st.warning("Customer not found.")
        st.stop()

    customer = customer_data.iloc[0]

    # --------------------------------------------------
    # BASIC CUSTOMER METRICS
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Customer ID",
            str(customer["customerID"])
        )

    with col2:
        st.metric(
            "Customer Tenure",
            f"{customer['tenure']} months"
        )

    with col3:
        st.metric(
            "Monthly Charges",
            f"${customer['MonthlyCharges']:,.2f}"
        )

    with col4:
        total_charges = pd.to_numeric(
            pd.Series([customer["TotalCharges"]]),
            errors="coerce"
        ).iloc[0]

        st.metric(
            "Total Charges",
            f"${total_charges:,.2f}"
            if pd.notna(total_charges)
            else "N/A"
        )

    # --------------------------------------------------
    # CUSTOMER INFORMATION
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer Information")

    details = {
        "Gender": customer["gender"],
        "Senior Citizen": customer["SeniorCitizen"],
        "Partner": customer["Partner"],
        "Dependents": customer["Dependents"],
        "Phone Service": customer["PhoneService"],
        "Internet Service": customer["InternetService"],
        "Contract": customer["Contract"],
        "Payment Method": customer["PaymentMethod"],
        "Paperless Billing": customer["PaperlessBilling"],
        "Tenure": f"{customer['tenure']} months"
    }

    details_df = pd.DataFrame(
        details.items(),
        columns=["Attribute", "Value"]
    )

    st.dataframe(
        details_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # CHURN STATUS
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer Churn Status")

    churn_status = str(customer["Churn"]).strip().lower()

    if churn_status == "yes":
        st.error("This customer has churned.")
    elif churn_status == "no":
        st.success("This customer is currently retained.")
    else:
        st.warning("Churn status is unavailable.")

    # --------------------------------------------------
    # CUSTOMER RISK ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer Risk Analysis")

    risk_score, risk_category = get_customer_risk(customer)

    risk_col1, risk_col2 = st.columns(2)

    with risk_col1:
        st.metric(
            "Customer Risk Score",
            f"{risk_score}/100"
        )

    with risk_col2:
        st.metric(
            "Risk Category",
            risk_category
        )

    st.progress(
        min(max(int(risk_score), 0), 100) / 100
    )

    if risk_category == "High":
        st.error("High risk category: Review this customer's retention needs.")
    elif risk_category == "Medium":
        st.warning("Medium risk category: Monitor customer engagement.")
    else:
        st.success("Low risk category: Continue regular engagement.")

    st.caption(
        "Note: This is a rule-based heuristic score, not an "
        "ML-predicted churn probability."
    )

    # --------------------------------------------------
    # RETENTION RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()
    st.subheader("Personalized Retention Recommendations")

    recommendations = get_retention_recommendations(customer)

    for index, recommendation in enumerate(recommendations, start=1):
        st.write(f"**{index}.** {recommendation}")

    # --------------------------------------------------
    # CUSTOMER CHARGE COMPARISON
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer Charges Comparison")

    comparison_df = pd.DataFrame({
        "Charge Type": ["Monthly Charges", "Total Charges"],
        "Amount": [
            float(customer["MonthlyCharges"]),
            float(total_charges) if pd.notna(total_charges) else 0
        ]
    })

    fig = px.bar(
        comparison_df,
        x="Charge Type",
        y="Amount",
        color="Charge Type",
        title="Individual Customer Charges",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # CUSTOMER PROFILE EXPORT
    # --------------------------------------------------

    st.divider()
    st.subheader("Export Customer Profile")

    export_data = pd.DataFrame([
        {"Attribute": key, "Value": str(value)}
        for key, value in details.items()
    ])

    export_data = pd.concat([
        export_data,
        pd.DataFrame([
            {"Attribute": "Churn Status", "Value": str(customer["Churn"])},
            {"Attribute": "Risk Score", "Value": str(risk_score)},
            {"Attribute": "Risk Category", "Value": risk_category}
        ])
    ], ignore_index=True)

    csv_data = export_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Profile (CSV)",
        data=csv_data,
        file_name=f"{selected_id}_profile.csv",
        mime="text/csv"
    )

except Exception as e:
    st.error(f"Unable to load customer profile: {e}")
