
import streamlit as st
import plotly.express as px

from src.data_loader import load_data
from src.advanced_analysis import (
    calculate_retention_analysis,
    calculate_customer_lifetime_value,
    calculate_churn_risk_score,
    calculate_revenue_exposure
)


st.set_page_config(
    page_title="Advanced Analytics | ChurnWatch",
    page_icon="📊",
    layout="wide"
)


st.title("Advanced Customer Analytics")

st.write(
    "Explore customer retention, historical value, "
    "rule-based churn risk and revenue exposure."
)

st.divider()


# Load data
@st.cache_data(ttl=300)
def get_data():
    return load_data(source="mysql")


try:
    df = get_data()

    if df.empty:
        st.warning("No customer data available.")
        st.stop()

except Exception as error:
    st.error(f"Unable to load customer data: {error}")
    st.stop()


# Retention Analysis
retention = calculate_retention_analysis(df)

st.subheader("Customer Retention Analysis")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Customers",
    f"{retention['total_customers']:,}"
)

c2.metric(
    "Retained Customers",
    f"{retention['retained_customers']:,}"
)

c3.metric(
    "Retention Rate",
    f"{retention['retention_rate']:.2f}%"
)


# CLV
st.divider()

st.subheader("Historical Customer Value")

clv = calculate_customer_lifetime_value(df)

st.metric(
    "Average Historical Value Proxy",
    f"${clv:,.2f}"
)

st.caption(
    "Calculated as Monthly Charges × Tenure. "
    "This is a historical estimate, not predicted future value."
)


# Revenue Exposure
st.divider()

st.subheader("Revenue Exposure Analysis")

exposure = calculate_revenue_exposure(df)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Churned Customers",
    f"{exposure['churned_customers']:,}"
)

c2.metric(
    "Historical Monthly Charges",
    f"${exposure['monthly_charges_exposure']:,.2f}"
)

c3.metric(
    "Average Monthly Charges",
    f"${exposure['average_monthly_charges']:,.2f}"
)


# Risk Analysis
st.divider()

st.subheader("Customer Churn Risk Analysis")

risk_df = calculate_churn_risk_score(df)

risk_counts = (
    risk_df["Risk_Category"]
    .value_counts()
    .reindex(["Low", "Medium", "High"], fill_value=0)
    .reset_index()
)

risk_counts.columns = ["Risk Category", "Customers"]

fig = px.bar(
    risk_counts,
    x="Risk Category",
    y="Customers",
    color="Risk Category",
    text_auto=True,
    title="Customer Distribution by Risk Category"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# Customer Risk Table
st.subheader("Customer Risk Details")

st.dataframe(
    risk_df[
        [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Risk_Score",
            "Risk_Category"
        ]
    ].sort_values(
        by="Risk_Score",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


# Download
csv_data = risk_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Customer Risk Analysis",
    data=csv_data,
    file_name="ChurnWatch_Customer_Risk.csv",
    mime="text/csv"
)


st.divider()

st.caption(
    "ChurnWatch | Advanced Customer Analytics"
)
