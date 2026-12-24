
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
# CHART THEME
# =====================================

CHART_TEMPLATE = "plotly_white"

COLORS = {
    "blue": "#2563EB",
    "red": "#DC2626",
    "green": "#16A34A",
    "orange": "#EA580C",
    "purple": "#7C3AED",
    "grey": "#64748B"
}


def style_chart(fig, height=400):

    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        margin=dict(l=20, r=20, t=65, b=20),
        title_font_size=17,
        legend_title_text=""
    )

    return fig


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def load_data():

    return load_cleaned_data(source="mysql")


try:

    df = load_data()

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

    st.error(f"Missing required columns: {missing}")
    st.stop()


df = df.copy()

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)

df["tenure"] = pd.to_numeric(
    df["tenure"],
    errors="coerce"
)

df["Churn"] = (
    df["Churn"]
    .astype(str)
    .str.strip()
)

df = df.dropna(
    subset=[
        "customerID",
        "Churn",
        "MonthlyCharges",
        "tenure"
    ]
)

df = df[
    df["Churn"].isin(["Yes", "No"])
]

if df.empty:
    st.warning("No valid customer records available.")
    st.stop()


# =====================================
# HEADER
# =====================================

st.title("💡 Business Intelligence & Insights")

st.write(
    "Transform customer data into actionable business insights. "
    "Analyze revenue exposure, churn patterns, customer retention "
    "and potential business improvement opportunities."
)

st.divider()


# =====================================
# SIDEBAR FILTERS
# =====================================

st.sidebar.header("Business Analysis Filters")

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

internet_options = sorted(
    df["InternetService"].dropna().unique().tolist()
)

payment_options = sorted(
    df["PaymentMethod"].dropna().unique().tolist()
)


if st.sidebar.button(
    "Reset Filters",
    use_container_width=True
):

    st.session_state["bi_contract"] = contract_options
    st.session_state["bi_internet"] = internet_options
    st.session_state["bi_payment"] = payment_options


selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    contract_options,
    default=contract_options,
    key="bi_contract"
)

selected_internet = st.sidebar.multiselect(
    "Internet Service",
    internet_options,
    default=internet_options,
    key="bi_internet"
)

selected_payments = st.sidebar.multiselect(
    "Payment Method",
    payment_options,
    default=payment_options,
    key="bi_payment"
)


filtered_df = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_internet)
    & df["PaymentMethod"].isin(selected_payments)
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

churned_count = len(churned)
retained_count = len(retained)

total_revenue = filtered_df["MonthlyCharges"].sum()

churned_revenue = churned["MonthlyCharges"].sum()

retained_revenue = retained["MonthlyCharges"].sum()

churn_rate = (
    churned_count / total_customers * 100
)

retention_rate = (
    retained_count / total_customers * 100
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

st.caption(
    f"Analysis based on {total_customers:,} customers "
    f"matching the selected filters."
)

st.divider()


# =====================================
# ANALYSIS TABS
# =====================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Revenue Analysis",
    "📄 Contract Analysis",
    "💳 Payment Analysis",
    "⚠️ Risk Analysis",
    "👥 Business Records"
])


# =====================================
# TAB 1: REVENUE ANALYSIS
# =====================================

with tab1:

    st.subheader("Revenue Performance")

    revenue_data = pd.DataFrame({
        "Customer Status": [
            "Retained",
            "Churned"
        ],
        "Monthly Charges": [
            retained_revenue,
            churned_revenue
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            revenue_data,
            names="Customer Status",
            values="Monthly Charges",
            hole=0.55,
            color="Customer Status",
            color_discrete_map={
                "Retained": COLORS["green"],
                "Churned": COLORS["red"]
            },
            title="Monthly Charges Distribution"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with col2:

        revenue_summary = pd.DataFrame({
            "Customer Status": [
                "Retained",
                "Churned"
            ],
            "Customers": [
                retained_count,
                churned_count
            ]
        })

        fig = px.bar(
            revenue_summary,
            x="Customer Status",
            y="Customers",
            color="Customer Status",
            text_auto=True,
            color_discrete_map={
                "Retained": COLORS["green"],
                "Churned": COLORS["red"]
            },
            title="Customer Distribution"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.info(
        f"Customers who have already churned are associated with "
        f"${churned_revenue:,.2f} in monthly charges."
    )

    st.caption(
        "This represents historical monthly charges associated "
        "with churned customers. It is not a forecast of future "
        "revenue loss."
    )

    st.subheader("Revenue Summary")

    st.dataframe(
        revenue_data,
        use_container_width=True,
        hide_index=True
    )


# =====================================
# TAB 2: CONTRACT ANALYSIS
# =====================================

with tab2:

    st.subheader("Contract-wise Business Performance")

    contract_analysis = filtered_df.groupby(
        "Contract",
        dropna=False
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
        contract_analysis["Churned_Customers"]
        / contract_analysis["Total_Customers"].replace(0, float("nan"))
    ) * 100

    contract_analysis["Retention_Rate"] = (
        100 - contract_analysis["Churn_Rate"]
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            contract_analysis,
            x="Contract",
            y="Churn_Rate",
            color="Contract",
            text_auto=".1f",
            title="Churn Rate by Contract"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            contract_analysis,
            x="Contract",
            y="Monthly_Revenue",
            color="Contract",
            text_auto=".2s",
            title="Monthly Charges by Contract"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("Contract Performance Table")

    st.dataframe(
        contract_analysis.round(2),
        use_container_width=True,
        hide_index=True
    )


# =====================================
# TAB 3: PAYMENT ANALYSIS
# =====================================

with tab3:

    st.subheader("Payment Method Analysis")

    payment_analysis = filtered_df.groupby(
        "PaymentMethod",
        dropna=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    payment_analysis["Churn_Rate"] = (
        payment_analysis["Churned_Customers"]
        / payment_analysis["Total_Customers"].replace(0, float("nan"))
    ) * 100

    payment_analysis["Retention_Rate"] = (
        100 - payment_analysis["Churn_Rate"]
    )

    fig = px.bar(
        payment_analysis,
        x="PaymentMethod",
        y="Churn_Rate",
        color="PaymentMethod",
        text_auto=".1f",
        title="Churn Rate by Payment Method"
    )

    st.plotly_chart(
        style_chart(fig, 450),
        use_container_width=True
    )

    st.subheader("Payment Performance Details")

    st.dataframe(
        payment_analysis.round(2),
        use_container_width=True,
        hide_index=True
    )

    if not payment_analysis.empty:

        highest_payment = payment_analysis.loc[
            payment_analysis["Churn_Rate"].idxmax()
        ]

        st.info(
            f"{highest_payment['PaymentMethod']} has the highest "
            f"observed churn rate "
            f"({highest_payment['Churn_Rate']:.2f}%) "
            "among the selected payment groups."
        )


# =====================================
# TAB 4: RISK ANALYSIS
# =====================================

with tab4:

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
            grouped["Churned_Customers"]
            / grouped["Total_Customers"].replace(0, float("nan"))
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

    fig = px.bar(
        risk_df,
        x="Category",
        y="Churn_Rate",
        color="Factor",
        barmode="group",
        title="Churn Rate Across Business Factors",
        text_auto=".1f"
    )

    st.plotly_chart(
        style_chart(fig, 450),
        use_container_width=True
    )

    st.subheader("Risk Group Details")

    st.dataframe(
        risk_df[
            [
                "Factor",
                "Category",
                "Total_Customers",
                "Churned_Customers",
                "Churn_Rate"
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These groups show historical churn-rate differences. "
        "They indicate associations, not proof that a particular "
        "factor causes churn."
    )


# =====================================
# TAB 5: BUSINESS RECORDS
# =====================================

with tab5:

    st.subheader("Customer Business Records")

    display_columns = [
        "customerID",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "tenure",
        "MonthlyCharges",
        "Churn"
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Customer Data (CSV)",
        data=csv_data,
        file_name="ChurnWatch_Business_Records.csv",
        mime="text/csv",
        key="download_business_csv"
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

    recommendations.append((
        "Contract Retention",
        f"{highest_contract} contract customers show the highest "
        f"observed churn rate ({highest_contract_rate:.2f}%). "
        "Review renewal experience, contract flexibility and "
        "customer feedback."
    ))


# Payment recommendation

payment_rates = (
    filtered_df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

if not payment_rates.empty:

    highest_payment = payment_rates.idxmax()

    highest_payment_rate = payment_rates.max()

    recommendations.append((
        "Payment Experience",
        f"{highest_payment} users show the highest observed "
        f"churn rate ({highest_payment_rate:.2f}%). "
        "Review payment convenience and customer support."
    ))


# Tenure recommendation

early_customers = filtered_df[
    filtered_df["tenure"] <= 12
]

if not early_customers.empty:

    early_churn = (
        (early_customers["Churn"] == "Yes").mean() * 100
    )

    recommendations.append((
        "New Customer Retention",
        f"Customers with up to 12 months of tenure have an "
        f"observed churn rate of {early_churn:.2f}%. "
        "Consider improving onboarding and early-stage support."
    ))


for title, recommendation in recommendations:

    st.info(
        f"**{title}**\n\n{recommendation}"
    )


# =====================================
# BUSINESS PERFORMANCE SUMMARY
# =====================================

st.divider()

st.subheader("📊 Business Performance Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.markdown("**Customer Overview**")

    st.write(f"Total customers: **{total_customers:,}**")
    st.write(f"Churned customers: **{churned_count:,}**")
    st.write(f"Retained customers: **{retained_count:,}**")
    st.write(f"Churn rate: **{churn_rate:.2f}%**")
    st.write(f"Retention rate: **{retention_rate:.2f}%**")

with summary_col2:

    st.markdown("**Revenue Overview**")

    st.write(f"Total monthly charges: **${total_revenue:,.2f}**")
    st.write(f"Retained customer charges: **${retained_revenue:,.2f}**")
    st.write(f"Churned customer charges: **${churned_revenue:,.2f}**")


# =====================================
# DOWNLOAD BUSINESS REPORT
# =====================================

st.divider()

st.subheader("📄 Download Business Report")

st.write(
    "Generate a PDF report using the customer records "
    "that match your currently selected filters."
)

try:

    pdf_data = generate_business_report(
        filtered_df
    )

    st.download_button(
        label="Download Business Report (PDF)",
        data=pdf_data,
        file_name="ChurnWatch_Business_Report.pdf",
        mime="application/pdf",
        key="download_business_pdf"
    )

except Exception as error:

    st.error(
        f"Report generation failed: {error}"
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Business Intelligence | "
    "Python, MySQL, Pandas, Plotly and Streamlit"
)
