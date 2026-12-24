
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_data as load_cleaned_data
from src.report_generator import generate_business_report


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Business Insights | ChurnWatch",
    page_icon="💡",
    layout="wide"
)


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def load_data():
    return load_cleaned_data(source="mysql")

try:
    df = load_data()

    if df.empty:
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
    "Churn",
    "Contract",
    "MonthlyCharges",
    "tenure",
    "PaymentMethod",
    "InternetService"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()


df = df.copy()

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df["tenure"] = pd.to_numeric(
    df["tenure"], errors="coerce"
)

df = df.dropna(
    subset=["MonthlyCharges", "Churn"]
)


# =====================================
# HEADER
# =====================================

st.title("💡 Business Intelligence & Insights")

st.write(
    "Convert customer data into actionable business insights. "
    "Understand revenue exposure, customer churn patterns "
    "and potential retention opportunities."
)

st.divider()


# =====================================
# SIDEBAR FILTERS
# =====================================

st.sidebar.subheader("Business Analysis Filters")

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

internet_options = sorted(
    df["InternetService"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    contract_options,
    default=contract_options
)

selected_internet = st.sidebar.multiselect(
    "Internet Service",
    internet_options,
    default=internet_options
)

filtered_df = df[
    df["Contract"].isin(selected_contracts) &
    df["InternetService"].isin(selected_internet)
].copy()


if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# =====================================
# BUSINESS METRICS
# =====================================

total_customers = len(filtered_df)

churned = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained = filtered_df[
    filtered_df["Churn"] == "No"
]

total_revenue = filtered_df["MonthlyCharges"].sum()

churned_revenue = churned["MonthlyCharges"].sum()

retained_revenue = retained["MonthlyCharges"].sum()

churn_rate = (
    len(churned) / total_customers * 100
)

retention_rate = (
    len(retained) / total_customers * 100
)


# =====================================
# KPI DISPLAY
# =====================================

st.subheader("Business Performance Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Monthly Charges",
    f"${total_revenue:,.2f}"
)

c2.metric(
    "Churned Customer Charges",
    f"${churned_revenue:,.2f}"
)

c3.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%"
)

c4.metric(
    "Retention Rate",
    f"{retention_rate:.2f}%"
)


# =====================================
# REVENUE ANALYSIS
# =====================================

st.divider()

st.subheader("Revenue Performance Analysis")

revenue_data = pd.DataFrame({
    "Customer Status": ["Retained", "Churned"],
    "Monthly Charges": [
        retained_revenue,
        churned_revenue
    ]
})

fig1 = px.pie(
    revenue_data,
    names="Customer Status",
    values="Monthly Charges",
    hole=0.5,
    title="Monthly Charges Distribution by Customer Status"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

st.caption(
    "Churned customer charges represent monthly charges "
    "associated with customers who have already churned. "
    "They are not a forecast of future revenue loss."
)


# =====================================
# CONTRACT BUSINESS ANALYSIS
# =====================================

st.divider()

st.subheader("Contract-wise Business Performance")

contract_analysis = filtered_df.groupby(
    "Contract"
).agg(
    Total_Customers=("customerID", "count"),

    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),

    Monthly_Revenue=(
        "MonthlyCharges",
        "sum"
    )
).reset_index()

contract_analysis["Churn_Rate"] = (
    contract_analysis["Churned_Customers"] /
    contract_analysis["Total_Customers"].replace(0, float("nan"))
) * 100


col1, col2 = st.columns(2)

with col1:

    fig2 = px.bar(
        contract_analysis,
        x="Contract",
        y="Churn_Rate",
        color="Contract",
        text_auto=".1f",
        title="Churn Rate by Contract"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


with col2:

    fig3 = px.bar(
        contract_analysis,
        x="Contract",
        y="Monthly_Revenue",
        color="Contract",
        text_auto=".2s",
        title="Monthly Charges by Contract"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


st.dataframe(
    contract_analysis,
    use_container_width=True,
    hide_index=True
)


# =====================================
# PAYMENT METHOD ANALYSIS
# =====================================

st.divider()

st.subheader("Payment Method Business Insights")

payment_analysis = filtered_df.groupby(
    "PaymentMethod"
).agg(
    Total_Customers=("customerID", "count"),

    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    )
).reset_index()

payment_analysis["Churn_Rate"] = (
    payment_analysis["Churned_Customers"] /
    payment_analysis["Total_Customers"].replace(0, float("nan"))
) * 100


fig4 = px.bar(
    payment_analysis,
    x="PaymentMethod",
    y="Churn_Rate",
    color="PaymentMethod",
    text_auto=".1f",
    title="Payment Method-wise Churn Rate"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)


# =====================================
# HIGH RISK CUSTOMER GROUPS
# =====================================

st.divider()

st.subheader("High-Risk Customer Groups")

risk_columns = [
    "Contract",
    "InternetService",
    "PaymentMethod"
]

risk_results = []

for column in risk_columns:

    grouped = filtered_df.groupby(
        column,
        dropna=False
    ).agg(
        Total_Customers=("Churn", "count"),

        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    grouped["Churn_Rate"] = (
        grouped["Churned_Customers"] /
        grouped["Total_Customers"].replace(0, float("nan"))
    ) * 100

    grouped = grouped.rename(
        columns={column: "Category"}
    )

    grouped["Factor"] = column

    risk_results.append(grouped)


risk_df = pd.concat(
    risk_results,
    ignore_index=True
)

risk_df = risk_df.sort_values(
    by="Churn_Rate",
    ascending=False
)

st.dataframe(
    risk_df[
        [
            "Factor",
            "Category",
            "Total_Customers",
            "Churned_Customers",
            "Churn_Rate"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# =====================================
# AUTOMATED BUSINESS RECOMMENDATIONS
# =====================================

st.divider()

st.subheader("🎯 Automated Business Recommendations")

recommendations = []

# Contract recommendation

contract_rates = (
    filtered_df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

if not contract_rates.empty:

    highest_contract = contract_rates.idxmax()

    highest_contract_rate = contract_rates.max()

    recommendations.append(
        (
            "Contract Retention",
            f"{highest_contract} contract customers "
            f"show the highest observed churn rate "
            f"({highest_contract_rate:.2f}%). "
            "Consider reviewing contract renewal "
            "experience and retention offers."
        )
    )


# Payment recommendation

payment_rates = (
    filtered_df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

if not payment_rates.empty:

    highest_payment = payment_rates.idxmax()

    highest_payment_rate = payment_rates.max()

    recommendations.append(
        (
            "Payment Experience",
            f"{highest_payment} users have the highest "
            f"observed churn rate "
            f"({highest_payment_rate:.2f}%). "
            "Review payment experience and customer feedback."
        )
    )


# Tenure recommendation

early_customers = filtered_df[
    filtered_df["tenure"] <= 12
]

if not early_customers.empty:

    early_churn = (
        (early_customers["Churn"] == "Yes").mean() * 100
    )

    recommendations.append(
        (
            "New Customer Retention",
            f"Customers with up to 12 months of tenure "
            f"have an observed churn rate of "
            f"{early_churn:.2f}%. "
            "Consider improving onboarding and early support."
        )
    )


for title, recommendation in recommendations:

    st.info(
        f"**{title}**\n\n{recommendation}"
    )


# =====================================
# BUSINESS SUMMARY
# =====================================

st.divider()

st.subheader("Business Performance Summary")

st.write(
    f"""
    - Total customers analyzed: **{total_customers:,}**
    - Churned customers: **{len(churned):,}**
    - Retained customers: **{len(retained):,}**
    - Overall churn rate: **{churn_rate:.2f}%**
    - Overall retention rate: **{retention_rate:.2f}%**
    - Monthly charges associated with churned customers:
      **${churned_revenue:,.2f}**
    """
)

# =====================================
# DOWNLOAD BUSINESS REPORT
# =====================================

st.divider()

st.subheader("Download Business Report")

try:
    pdf_data = generate_business_report(filtered_df)

    st.download_button(
        label="Download Business Report (PDF)",
        data=pdf_data,
        file_name="ChurnWatch_Business_Report.pdf",
        mime="application/pdf",
        key="download_business_pdf"
    )

except Exception as error:
    st.error(f"Report generation failed: {error}")

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Business Intelligence | "
    "Python, MySQL, Pandas, Plotly and Streamlit"
)

from src.report_generator import generate_business_report

st.subheader("Download Business Report")

try:
    pdf_data = generate_business_report(df)

    st.download_button(
        label="Download Business Report (PDF)",
        data=pdf_data,
        file_name="ChurnWatch_Business_Report.pdf",
        mime="application/pdf"
    )

except Exception as e:
    st.error(f"Report generation failed: {e}")