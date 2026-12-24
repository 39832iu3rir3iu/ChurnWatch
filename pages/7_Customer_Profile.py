
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.customer_insights import (
    get_customer_risk,
    get_retention_recommendations
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Profile | ChurnWatch",
    page_icon="👤",
    layout="wide"
)


# =====================================
# CHART THEME
# =====================================

def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        title_font_size=17,
        legend_title_text=""
    )

    return fig


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def get_customer_data():

    return load_data(source="mysql")


try:

    df = get_customer_data()

    if df is None or df.empty:

        st.warning("No customer data available.")
        st.stop()

except Exception as error:

    st.error(f"Database connection error: {error}")
    st.stop()


# =====================================
# DATA VALIDATION
# =====================================

required_columns = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


df = df.copy()

df["customerID"] = (
    df["customerID"].astype(str).str.strip()
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["tenure"] = pd.to_numeric(
    df["tenure"],
    errors="coerce"
)


# =====================================
# HEADER
# =====================================

st.title("👤 Customer Search & Profile")

st.write(
    "Explore individual customer information, "
    "billing history, churn status, risk assessment "
    "and retention opportunities."
)

st.divider()


# =====================================
# CUSTOMER SEARCH
# =====================================

st.subheader("🔎 Find a Customer")

customer_ids = sorted(
    df["customerID"]
    .dropna()
    .unique()
    .tolist()
)

if not customer_ids:

    st.warning("No valid customer IDs found.")
    st.stop()


search_col, info_col = st.columns([2, 1])

with search_col:

    selected_id = st.selectbox(
        "Select Customer ID",
        customer_ids,
        key="profile_customer_search"
    )

with info_col:

    st.metric(
        "Available Customers",
        f"{len(customer_ids):,}"
    )


customer_data = df[
    df["customerID"] == selected_id
]

if customer_data.empty:

    st.warning("Customer not found.")
    st.stop()


customer = customer_data.iloc[0]


# =====================================
# CUSTOMER METRICS
# =====================================

st.divider()

st.subheader("📊 Customer Overview")

total_charges = customer["TotalCharges"]

monthly_charges = customer["MonthlyCharges"]

tenure = customer["tenure"]

total_charges_display = (
    f"${total_charges:,.2f}"
    if pd.notna(total_charges)
    else "N/A"
)

monthly_display = (
    f"${monthly_charges:,.2f}"
    if pd.notna(monthly_charges)
    else "N/A"
)

tenure_display = (
    f"{tenure:.0f} months"
    if pd.notna(tenure)
    else "N/A"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Customer ID",
    selected_id
)

c2.metric(
    "Customer Tenure",
    tenure_display
)

c3.metric(
    "Monthly Charges",
    monthly_display
)

c4.metric(
    "Total Charges",
    total_charges_display
)


# =====================================
# CHURN STATUS
# =====================================

st.divider()

st.subheader("Customer Churn Status")

churn_status = str(
    customer["Churn"]
).strip().lower()


if churn_status == "yes":

    st.error(
        "Churned Customer | This customer has already left the service."
    )

elif churn_status == "no":

    st.success(
        "Retained Customer | This customer is currently active."
    )

else:

    st.warning(
        "Customer churn status is unavailable."
    )


# =====================================
# CUSTOMER INFORMATION TABS
# =====================================

st.divider()

st.subheader("Customer Information")

tab1, tab2, tab3 = st.tabs([
    "👤 Personal Information",
    "🌐 Service Information",
    "💳 Billing Information"
])


with tab1:

    personal_details = {
        "Gender": customer["gender"],
        "Senior Citizen": customer["SeniorCitizen"],
        "Partner": customer["Partner"],
        "Dependents": customer["Dependents"]
    }

    personal_df = pd.DataFrame(
        personal_details.items(),
        columns=["Attribute", "Value"]
    )

    st.dataframe(
        personal_df,
        use_container_width=True,
        hide_index=True
    )


with tab2:

    service_details = {
        "Phone Service": customer["PhoneService"],
        "Internet Service": customer["InternetService"],
        "Contract": customer["Contract"]
    }

    service_df = pd.DataFrame(
        service_details.items(),
        columns=["Attribute", "Value"]
    )

    st.dataframe(
        service_df,
        use_container_width=True,
        hide_index=True
    )


with tab3:

    billing_details = {
        "Payment Method": customer["PaymentMethod"],
        "Paperless Billing": customer["PaperlessBilling"],
        "Monthly Charges": monthly_display,
        "Total Charges": total_charges_display
    }

    billing_df = pd.DataFrame(
        billing_details.items(),
        columns=["Attribute", "Value"]
    )

    st.dataframe(
        billing_df,
        use_container_width=True,
        hide_index=True
    )


# =====================================
# CUSTOMER RISK ANALYSIS
# =====================================

st.divider()

st.subheader("⚠️ Customer Risk Analysis")

try:

    risk_score, risk_category = get_customer_risk(
        customer
    )

    risk_score = float(risk_score)

    risk_score = max(
        0,
        min(100, risk_score)
    )

    risk_col1, risk_col2 = st.columns(2)

    with risk_col1:

        st.metric(
            "Customer Risk Score",
            f"{risk_score:.0f}/100"
        )

    with risk_col2:

        st.metric(
            "Risk Category",
            str(risk_category)
        )

    st.progress(
        risk_score / 100
    )

    if risk_category == "High":

        st.error(
            "High Risk | Review this customer's "
            "retention requirements."
        )

    elif risk_category == "Medium":

        st.warning(
            "Medium Risk | Monitor customer engagement "
            "and service experience."
        )

    else:

        st.success(
            "Low Risk | Continue regular customer engagement."
        )

except Exception as error:

    st.error(
        f"Risk analysis unavailable: {error}"
    )

    risk_score = None
    risk_category = "Unavailable"


st.caption(
    "Risk assessment is based on rule-based heuristics. "
    "It is not an ML-predicted churn probability."
)


# =====================================
# RETENTION RECOMMENDATIONS
# =====================================

st.divider()

st.subheader("🎯 Retention Recommendations")

try:

    recommendations = get_retention_recommendations(
        customer
    )

    if recommendations:

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):

            st.info(
                f"**Recommendation {index}**\n\n"
                f"{recommendation}"
            )

    else:

        st.success(
            "No specific retention recommendations "
            "are available for this customer."
        )

except Exception as error:

    st.warning(
        f"Recommendations unavailable: {error}"
    )


# =====================================
# CUSTOMER CHARGES ANALYSIS
# =====================================

st.divider()

st.subheader("💰 Customer Charges Analysis")

if pd.notna(monthly_charges):

    comparison_data = pd.DataFrame({
        "Charge Type": [
            "Monthly Charges",
            "Total Charges"
        ],
        "Amount": [
            monthly_charges,
            total_charges if pd.notna(total_charges) else 0
        ]
    })

    fig = px.bar(
        comparison_data,
        x="Charge Type",
        y="Amount",
        color="Charge Type",
        text_auto=".2f",
        title="Individual Customer Charges"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

else:

    st.info(
        "Charge comparison is unavailable because "
        "monthly charges are missing."
    )


# =====================================
# CUSTOMER PROFILE EXPORT
# =====================================

st.divider()

st.subheader("📥 Export Customer Profile")

export_details = {
    "Customer ID": selected_id,
    "Gender": customer["gender"],
    "Senior Citizen": customer["SeniorCitizen"],
    "Partner": customer["Partner"],
    "Dependents": customer["Dependents"],
    "Tenure": tenure_display,
    "Phone Service": customer["PhoneService"],
    "Internet Service": customer["InternetService"],
    "Contract": customer["Contract"],
    "Payment Method": customer["PaymentMethod"],
    "Paperless Billing": customer["PaperlessBilling"],
    "Monthly Charges": monthly_display,
    "Total Charges": total_charges_display,
    "Churn Status": customer["Churn"],
    "Risk Score": (
        f"{risk_score:.0f}"
        if risk_score is not None
        else "Unavailable"
    ),
    "Risk Category": risk_category
}

export_df = pd.DataFrame(
    export_details.items(),
    columns=["Attribute", "Value"]
)

csv_data = export_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Customer Profile (CSV)",
    data=csv_data,
    file_name=f"{selected_id}_profile.csv",
    mime="text/csv",
    key="download_customer_profile"
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Intelligence | "
    "Python, MySQL, Pandas, Plotly and Streamlit"
)
