
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_data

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
def get_customer_data():
    return load_data(source="csv")

df = get_customer_data()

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

# ==========================================
# CUSTOMER RISK CLASSIFICATION
# ==========================================

def classify_risk(churn_rate):
    if churn_rate >= 50:
        return "High Risk"
    elif churn_rate >= 25:
        return "Medium Risk"
    else:
        return "Low Risk"


risk_analysis["Risk_Category"] = (
    risk_analysis["Churn_Rate"].apply(classify_risk)
)

st.divider()

st.header("🚦 Customer Risk Classification")

st.markdown(
    "Classify customer segments based on their observed "
    "churn rates to identify retention priorities."
)

risk_counts = (
    risk_analysis["Risk_Category"]
    .value_counts()
    .reindex(
        ["High Risk", "Medium Risk", "Low Risk"],
        fill_value=0
    )
)

col1, col2, col3 = st.columns(3)

col1.metric("🔴 High Risk Segments", int(risk_counts["High Risk"]))
col2.metric("🟠 Medium Risk Segments", int(risk_counts["Medium Risk"]))
col3.metric("🟢 Low Risk Segments", int(risk_counts["Low Risk"]))

risk_chart_data = risk_counts.reset_index()
risk_chart_data.columns = ["Risk Category", "Number of Segments"]

fig_classification = px.bar(
    risk_chart_data,
    x="Risk Category",
    y="Number of Segments",
    color="Risk Category",
    text="Number of Segments",
    title="Customer Segments by Risk Category",
    color_discrete_map={
        "High Risk": "#F87171",
        "Medium Risk": "#FBBF24",
        "Low Risk": "#34D399"
    }
)

st.plotly_chart(
    fig_classification,
    use_container_width=True
)

st.subheader("Risk Classification Details")

st.dataframe(
    risk_analysis[
        [
            "Contract",
            "InternetService",
            "Total_Customers",
            "Churned_Customers",
            "Churn_Rate",
            "Risk_Category",
            "Monthly_Charges_at_Risk"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Risk thresholds: High ≥ 50%, Medium ≥ 25% and < 50%, "
    "Low < 25%. These are analytical thresholds, not "
    "machine-learning predictions."
)

# ==========================================
# RETENTION OPPORTUNITY ANALYSIS
# ==========================================

st.divider()

st.header("💰 Retention Opportunity Analysis")

st.markdown(
    "Identify customer segments with the highest "
    "monthly charges associated with churned customers."
)

retention_analysis = risk_analysis.copy()

retention_analysis = retention_analysis.sort_values(
    "Monthly_Charges_at_Risk",
    ascending=False
)

# Highest revenue exposure
highest_exposure = retention_analysis.iloc[0]

# Highest churn volume
highest_churn_volume = retention_analysis.sort_values(
    "Churned_Customers",
    ascending=False
).iloc[0]

col1, col2 = st.columns(2)

col1.metric(
    "Highest Monthly Charges at Risk",
    f'${highest_exposure["Monthly_Charges_at_Risk"]:,.2f}'
)

col2.metric(
    "Highest Churned Customer Segment",
    str(highest_churn_volume["Contract"])
)

# Revenue exposure chart
fig_exposure = px.bar(
    retention_analysis,
    x="Contract",
    y="Monthly_Charges_at_Risk",
    color="InternetService",
    barmode="group",
    text_auto=".2s",
    title="Monthly Charges at Risk by Customer Segment"
)

st.plotly_chart(
    fig_exposure,
    use_container_width=True
)

# Retention recommendations
st.subheader("🎯 Business Recommendations")

st.info(
    f'The {highest_exposure["Contract"]} contract segment '
    f'with {highest_exposure["InternetService"]} internet service '
    f'has the highest monthly charges associated with churned '
    f'customers (${highest_exposure["Monthly_Charges_at_Risk"]:,.2f}). '
    f'This segment deserves further investigation for retention opportunities.'
)

st.caption(
    "Monthly Charges at Risk represents the current monthly charges "
    "of churned customers. It is not confirmed future revenue loss."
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


# ==========================================
# CUSTOMER SEGMENT COMPARISON
# ==========================================

st.divider()

st.header("⚖️ Customer Segment Comparison")

st.markdown(
    "Compare customer groups to understand differences "
    "in churn behaviour, monthly charges and tenure."
)

contract_options = sorted(df["Contract"].dropna().unique())

if len(contract_options) >= 2:

    col1, col2 = st.columns(2)

    with col1:
        segment_a = st.selectbox(
            "Select First Contract",
            contract_options,
            index=0,
            key="comparison_segment_a"
        )

    with col2:
        segment_b = st.selectbox(
            "Select Second Contract",
            contract_options,
            index=1,
            key="comparison_segment_b"
        )

    comparison_df = df[
        df["Contract"].isin([segment_a, segment_b])
    ].copy()

    comparison = comparison_df.groupby("Contract").agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        ),
        Average_Monthly_Charges=("MonthlyCharges", "mean"),
        Average_Tenure=("tenure", "mean")
    ).reset_index()

    comparison["Churn_Rate"] = (
        comparison["Churned_Customers"]
        / comparison["Total_Customers"]
    ) * 100

    st.subheader("Comparison Results")

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig_comparison = px.bar(
        comparison,
        x="Contract",
        y="Churn_Rate",
        color="Contract",
        text_auto=".2f",
        title="Churn Rate Comparison",
        labels={"Churn_Rate": "Churn Rate (%)"}
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

else:
    st.warning("At least two contract types are required.")


# ==========================================
# DOWNLOADABLE ANALYSIS REPORT
# ==========================================

st.divider()

st.header("📥 Download Analysis Report")

st.markdown(
    "Export customer risk analysis results for "
    "further analysis and business reporting."
)

report_columns = [
    "Contract",
    "InternetService",
    "Total_Customers",
    "Churned_Customers",
    "Churn_Rate",
    "Risk_Category",
    "Monthly_Charges_at_Risk"
]

report_df = risk_analysis[report_columns].copy()

report_df["Churn_Rate"] = report_df["Churn_Rate"].round(2)
report_df["Monthly_Charges_at_Risk"] = (
    report_df["Monthly_Charges_at_Risk"].round(2)
)

csv_data = report_df.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="📊 Download Churn Risk Report",
    data=csv_data,
    file_name="ChurnWatch_Risk_Analysis.csv",
    mime="text/csv",
    use_container_width=True
)

st.caption(
    "Report contains aggregated customer segment data, "
    "not individual customer records."
)


# ==========================================
# EXECUTIVE SUMMARY
# ==========================================

st.divider()

st.header("📌 Executive Summary")

total_customers = int(risk_analysis["Total_Customers"].sum())
total_churned = int(risk_analysis["Churned_Customers"].sum())

overall_churn_rate = (
    (total_churned / total_customers) * 100
    if total_customers > 0 else 0
)

total_monthly_charges_at_risk = (
    risk_analysis["Monthly_Charges_at_Risk"].sum()
)

highest_churn_segment = risk_analysis.loc[
    risk_analysis["Churn_Rate"].idxmax()
]

highest_exposure_segment = risk_analysis.loc[
    risk_analysis["Monthly_Charges_at_Risk"].idxmax()
]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Overall Churn Rate",
    f"{overall_churn_rate:.2f}%"
)

col2.metric(
    "Total Churned Customers",
    f"{total_churned:,}"
)

col3.metric(
    "Monthly Charges at Risk",
    f"${total_monthly_charges_at_risk:,.2f}"
)

st.subheader("Key Business Findings")

st.markdown(
    f"""
    **1. Overall Customer Churn**

    The overall observed churn rate is {overall_churn_rate:.2f}%.

    **2. Highest Churn Segment**

    {highest_churn_segment['Contract']} contract with
    {highest_churn_segment['InternetService']} internet service
    has the highest observed churn rate of
    {highest_churn_segment['Churn_Rate']:.2f}%.

    **3. Highest Monthly Charges Exposure**

    {highest_exposure_segment['Contract']} contract with
    {highest_exposure_segment['InternetService']} internet service
    has the highest monthly charges associated with churned
    customers: ${highest_exposure_segment['Monthly_Charges_at_Risk']:,.2f}.

    **4. Business Priority**

    Investigate customer experience, pricing concerns and
    service-related issues in high-churn segments before
    designing targeted retention strategies.
    """
)

st.caption(
    "Findings are based on observed historical customer data "
    "and do not establish causal relationships."
)
