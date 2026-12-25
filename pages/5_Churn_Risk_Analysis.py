
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_customer_data

st.set_page_config(
    page_title="Churn Risk Analysis",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Churn Risk Analysis")
st.markdown(
    "Identify customer segments with higher churn rates "
    "to support targeted retention strategies."
)

@st.cache_data
def load_data():
    return load_customer_data(source="csv")

df = load_data()

if df is None or df.empty:
    st.error("Customer data could not be loaded.")
    st.stop()

required_columns = [
    "customerID", "Contract", "InternetService",
    "Churn", "MonthlyCharges"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

risk_analysis = df.groupby(
    ["Contract", "InternetService"]
).agg(
    Total_Customers=("customerID", "count"),
    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),
    Monthly_Charges_at_Risk=(
        "MonthlyCharges",
        lambda x: x[df.loc[x.index, "Churn"] == "Yes"].sum()
    )
).reset_index()

risk_analysis["Churn_Rate"] = (
    risk_analysis["Churned_Customers"]
    / risk_analysis["Total_Customers"]
) * 100

risk_analysis = risk_analysis.sort_values(
    "Churn_Rate", ascending=False
)

if risk_analysis.empty:
    st.info("No customer segments available.")
    st.stop()

highest_risk = risk_analysis.iloc[0]

col1, col2 = st.columns(2)

col1.metric(
    "Highest Risk Segment",
    str(highest_risk["Contract"])
)

col2.metric(
    "Segment Churn Rate",
    f'{highest_risk["Churn_Rate"]:.2f}%'
)

fig = px.bar(
    risk_analysis,
    x="Contract",
    y="Churn_Rate",
    color="InternetService",
    barmode="group",
    text_auto=".1f",
    title="Churn Risk by Contract and Internet Service"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Customer Segment Risk Details")

st.dataframe(
    risk_analysis,
    use_container_width=True,
    hide_index=True
)

st.subheader("💡 Retention Recommendation")

st.info(
    f'{highest_risk["Contract"]} contract with '
    f'{highest_risk["InternetService"]} internet service '
    f'has the highest observed churn rate of '
    f'{highest_risk["Churn_Rate"]:.2f}%.'
)
