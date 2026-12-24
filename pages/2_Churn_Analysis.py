
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data as load_cleaned_data


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Churn Analysis | ChurnWatch",
    page_icon="📉",
    layout="wide"
)


# ==========================================
# CHART THEME
# ==========================================

COLORS = {
    "Yes": "#EF4444",
    "No": "#10B981",
    "Primary": "#3B82F6",
    "Secondary": "#8B5CF6",
    "Warning": "#F59E0B"
}

TEMPLATE = "plotly_white"


def style_chart(fig, height=400):

    fig.update_layout(
        template=TEMPLATE,
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        font=dict(
            family="Arial",
            size=12,
            color="#334155"
        ),
        title_font=dict(
            size=17,
            color="#1E293B"
        ),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="white",
            font_size=12
        )
    )

    return fig


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data(ttl=300)
def load_data():

    return load_cleaned_data(source="mysql")


try:

    df = load_data()

    if df is None or df.empty:
        st.warning("No customer records found.")
        st.stop()

except Exception as error:

    st.error(f"Unable to load customer data: {error}")
    st.stop()


# ==========================================
# DATA VALIDATION
# ==========================================

required_columns = [
    "customerID",
    "Churn",
    "Contract",
    "tenure",
    "MonthlyCharges",
    "PaymentMethod",
    "InternetService"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


df = df.copy()

df["tenure"] = pd.to_numeric(
    df["tenure"], errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📉 Churn Analysis")

st.sidebar.caption("CUSTOMER CHURN INTELLIGENCE")

st.sidebar.divider()

st.sidebar.subheader("Analysis Filters")

contracts = sorted(
    df["Contract"].dropna().unique().tolist()
)

services = sorted(
    df["InternetService"].dropna().unique().tolist()
)

payments = sorted(
    df["PaymentMethod"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    options=contracts,
    default=contracts,
    key="churn_contract_filter"
)

selected_services = st.sidebar.multiselect(
    "Internet Service",
    options=services,
    default=services,
    key="churn_service_filter"
)

selected_payments = st.sidebar.multiselect(
    "Payment Method",
    options=payments,
    default=payments,
    key="churn_payment_filter"
)

st.sidebar.divider()

if st.sidebar.button(
    "Reset Filters",
    use_container_width=True
):

    st.session_state["churn_contract_filter"] = contracts
    st.session_state["churn_service_filter"] = services
    st.session_state["churn_payment_filter"] = payments

    st.rerun()


# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_services)
    & df["PaymentMethod"].isin(selected_payments)
].copy()


# ==========================================
# PAGE HEADER
# ==========================================

st.title("📉 Customer Churn Analysis")

st.markdown(
    """
    Explore customer churn behaviour, compare retention
    patterns and identify the customer attributes associated
    with higher churn rates.
    """
)

st.divider()


# ==========================================
# EMPTY DATA HANDLING
# ==========================================

total_customers = len(filtered_df)

if total_customers == 0:

    st.warning(
        "No customers match the selected filters. "
        "Please change your filter selection."
    )

    st.stop()


# ==========================================
# KPI CALCULATIONS
# ==========================================

churned = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained = filtered_df[
    filtered_df["Churn"] == "No"
]

churn_count = len(churned)
retained_count = len(retained)

churn_rate = (
    churn_count / total_customers * 100
)

retention_rate = (
    retained_count / total_customers * 100
)

avg_churn_tenure = churned["tenure"].mean()

avg_monthly_charge = filtered_df["MonthlyCharges"].mean()

revenue_exposure = churned["MonthlyCharges"].sum()


# ==========================================
# KPI CARDS
# ==========================================

st.subheader("Churn Performance Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

with col2:

    st.metric(
        "Churned Customers",
        f"{churn_count:,}"
    )

with col3:

    st.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

with col4:

    st.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

st.divider()


# ==========================================
# ANALYTICS TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Contract Analysis",
    "⏳ Tenure Analysis",
    "💳 Payment Analysis",
    "🌐 Internet Analysis",
    "📋 Customer Records"
])


# ==========================================
# TAB 1: CONTRACT ANALYSIS
# ==========================================

with tab1:

    st.subheader("Contract-wise Churn Performance")

    contract_data = pd.crosstab(
        filtered_df["Contract"],
        filtered_df["Churn"],
        normalize="index"
    ).reset_index()

    contract_data = contract_data.melt(
        id_vars="Contract",
        var_name="Churn Status",
        value_name="Percentage"
    )

    fig1 = px.bar(
        contract_data,
        x="Contract",
        y="Percentage",
        color="Churn Status",
        barmode="group",
        text_auto=".1%",
        title="Churn Rate by Contract Type",
        color_discrete_map=COLORS
    )

    fig1.update_yaxes(
        tickformat=".0%",
        title="Customer Percentage"
    )

    fig1.update_layout(
        xaxis_title="Contract Type"
    )

    st.plotly_chart(
        style_chart(fig1),
        use_container_width=True
    )

    st.divider()

    st.subheader("Contract Performance Details")

    contract_summary = filtered_df.groupby(
        "Contract"
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    contract_summary["Churn_Rate"] = (
        contract_summary["Churned_Customers"]
        / contract_summary["Total_Customers"]
    ) * 100

    st.dataframe(
        contract_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 2: TENURE ANALYSIS
# ==========================================

with tab2:

    st.subheader("Customer Tenure and Churn")

    tenure_df = filtered_df.dropna(
        subset=["tenure"]
    ).copy()

    tenure_df["Tenure Group"] = pd.cut(
        tenure_df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    )

    tenure_data = tenure_df.groupby(
        "Tenure Group",
        observed=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    tenure_data["Churn_Rate"] = (
        tenure_data["Churned_Customers"]
        / tenure_data["Total_Customers"].replace(0, float("nan"))
    ) * 100

    fig2 = px.bar(
        tenure_data,
        x="Tenure Group",
        y="Churn_Rate",
        text_auto=".1f",
        color="Churn_Rate",
        color_continuous_scale="Reds",
        title="Churn Rate Across Customer Tenure Groups"
    )

    fig2.update_layout(
        xaxis_title="Customer Tenure",
        yaxis_title="Churn Rate (%)"
    )

    st.plotly_chart(
        style_chart(fig2),
        use_container_width=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Churned Tenure",
        f"{avg_churn_tenure:.1f} Months"
        if pd.notna(avg_churn_tenure)
        else "N/A"
    )

    average_retained_tenure = retained["tenure"].mean()

    col2.metric(
        "Average Retained Tenure",
        f"{average_retained_tenure:.1f} Months"
        if pd.notna(average_retained_tenure)
        else "N/A"
    )

    st.dataframe(
        tenure_data,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 3: PAYMENT ANALYSIS
# ==========================================

with tab3:

    st.subheader("Payment Method and Customer Churn")

    payment_data = pd.crosstab(
        filtered_df["PaymentMethod"],
        filtered_df["Churn"],
        normalize="index"
    ).reset_index()

    payment_data = payment_data.melt(
        id_vars="PaymentMethod",
        var_name="Churn Status",
        value_name="Percentage"
    )

    fig3 = px.bar(
        payment_data,
        x="PaymentMethod",
        y="Percentage",
        color="Churn Status",
        barmode="group",
        text_auto=".1%",
        color_discrete_map=COLORS,
        title="Churn Rate by Payment Method"
    )

    fig3.update_yaxes(
        tickformat=".0%",
        title="Customer Percentage"
    )

    fig3.update_layout(
        xaxis_title="Payment Method"
    )

    st.plotly_chart(
        style_chart(fig3),
        use_container_width=True
    )

    payment_summary = filtered_df.groupby(
        "PaymentMethod"
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    payment_summary["Churn_Rate"] = (
        payment_summary["Churned_Customers"]
        / payment_summary["Total_Customers"]
    ) * 100

    st.dataframe(
        payment_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 4: INTERNET SERVICE ANALYSIS
# ==========================================

with tab4:

    st.subheader("Internet Service and Churn")

    internet_data = pd.crosstab(
        filtered_df["InternetService"],
        filtered_df["Churn"],
        normalize="index"
    ).reset_index()

    internet_data = internet_data.melt(
        id_vars="InternetService",
        var_name="Churn Status",
        value_name="Percentage"
    )

    fig4 = px.bar(
        internet_data,
        x="InternetService",
        y="Percentage",
        color="Churn Status",
        barmode="group",
        text_auto=".1%",
        color_discrete_map=COLORS,
        title="Churn Rate by Internet Service"
    )

    fig4.update_yaxes(
        tickformat=".0%",
        title="Customer Percentage"
    )

    fig4.update_layout(
        xaxis_title="Internet Service"
    )

    st.plotly_chart(
        style_chart(fig4),
        use_container_width=True
    )

    st.divider()

    st.subheader("Monthly Charges by Churn Status")

    fig5 = px.box(
        filtered_df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map=COLORS,
        title="Monthly Charges Distribution"
    )

    fig5.update_layout(
        xaxis_title="Customer Churn Status",
        yaxis_title="Monthly Charges ($)"
    )

    st.plotly_chart(
        style_chart(fig5),
        use_container_width=True
    )


# ==========================================
# TAB 5: CUSTOMER RECORDS
# ==========================================

with tab5:

    st.subheader("Filtered Customer Records")

    st.caption(
        f"Showing {total_customers:,} customer records."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Customer Data",
        data=csv_data,
        file_name="churnwatch_churn_analysis.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# BUSINESS INSIGHTS
# ==========================================

st.divider()

st.header("💡 Key Business Insights")

col1, col2 = st.columns(2)

with col1:

    contract_rates = filtered_df.groupby(
        "Contract"
    )["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    if not contract_rates.empty:

        highest_contract = contract_rates.idxmax()

        highest_contract_rate = contract_rates.max()

        st.info(
            f"**Contract Insight:** "
            f"{highest_contract} contract customers "
            f"show the highest churn rate "
            f"({highest_contract_rate:.2f}%)."
        )

    payment_rates = filtered_df.groupby(
        "PaymentMethod"
    )["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    if not payment_rates.empty:

        highest_payment = payment_rates.idxmax()

        highest_payment_rate = payment_rates.max()

        st.info(
            f"**Payment Insight:** "
            f"{highest_payment} has the highest "
            f"observed churn rate "
            f"({highest_payment_rate:.2f}%)."
        )

with col2:

    st.metric(
        "Average Monthly Charges",
        f"${avg_monthly_charge:,.2f}"
        if pd.notna(avg_monthly_charge)
        else "N/A"
    )

    st.metric(
        "Monthly Charges of Churned Customers",
        f"${revenue_exposure:,.2f}"
    )

    st.caption(
        "Revenue exposure is the sum of monthly charges "
        "associated with customers who have already churned. "
        "It is not a future revenue forecast."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Intelligence Platform"
)

st.caption(
    "Powered by Python, Streamlit, MySQL, Pandas and Plotly"
)
