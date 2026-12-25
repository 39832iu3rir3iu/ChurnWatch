
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_data as load_customer_data


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ChurnWatch | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# THEME & CONSTANTS
# ==========================================

CHURN_COLORS = {
    "Yes": "#E76F51",
    "No": "#2A9D8F"
}

PLOT_TEMPLATE = "plotly_white"


# ==========================================
# LOAD DATA
# ==========================================
@st.cache_data(ttl=300)
def load_data():
    return load_customer_data(source="csv")


try:
    df = load_data()

    if df is None or df.empty:
        st.error("No customer data available. Please check your database.")
        st.stop()

except Exception as e:
    st.error(f"Unable to load customer data: {e}")
    st.stop()


# ==========================================
# VALIDATE DATA
# ==========================================

required_columns = [
    "customerID",
    "Contract",
    "InternetService",
    "gender",
    "Churn",
    "MonthlyCharges",
    "tenure",
    "PaymentMethod"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 ChurnWatch")

st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")

st.sidebar.divider()

st.sidebar.subheader("Dashboard Filters")

st.sidebar.caption("Customize your customer analysis.")

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

internet_options = sorted(
    df["InternetService"].dropna().unique().tolist()
)

gender_options = sorted(
    df["gender"].dropna().unique().tolist()
)

contract_filter = st.sidebar.multiselect(
    "Contract Type",
    options=contract_options,
    default=contract_options
)

internet_filter = st.sidebar.multiselect(
    "Internet Service",
    options=internet_options,
    default=internet_options
)

gender_filter = st.sidebar.multiselect(
    "Gender",
    options=gender_options,
    default=gender_options
)

st.sidebar.divider()

if st.sidebar.button("Reset Filters", use_container_width=True):
    st.rerun()

st.sidebar.caption(
    "ChurnWatch | Customer Churn Analytics"
)


# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df[
    df["Contract"].isin(contract_filter)
    & df["InternetService"].isin(internet_filter)
    & df["gender"].isin(gender_filter)
].copy()


# ==========================================
# CALCULATE KPIs
# ==========================================

total_customers = len(filtered_df)

churned_customers = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained_customers = filtered_df[
    filtered_df["Churn"] == "No"
]

churn_count = len(churned_customers)
retained_count = len(retained_customers)

churn_rate = (
    churn_count / total_customers * 100
    if total_customers > 0 else 0
)

retention_rate = (
    retained_count / total_customers * 100
    if total_customers > 0 else 0
)

revenue_exposure = churned_customers[
    "MonthlyCharges"
].sum()


# ==========================================
# HEADER
# ==========================================

st.title("📊 ChurnWatch")

st.subheader("Customer Churn Intelligence Dashboard")

st.markdown(
    "Monitor customer retention, analyze churn patterns, "
    "and explore business performance through interactive analytics."
)

st.divider()

# Active filter information

st.caption(
    f"Showing analysis for {total_customers:,} customers"
)


# ==========================================
# HANDLE EMPTY FILTER RESULTS
# ==========================================

if total_customers == 0:

    st.warning(
        "No customers match the selected filters. "
        "Please change your dashboard filters."
    )

    st.stop()


# ==========================================
# KPI CARDS
# ==========================================

st.subheader("Business Performance Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Customers",
        value=f"{total_customers:,}"
    )

with col2:
    st.metric(
        label="Churned Customers",
        value=f"{churn_count:,}"
    )

with col3:
    st.metric(
        label="Churn Rate",
        value=f"{churn_rate:.2f}%"
    )

with col4:
    st.metric(
        label="Monthly Charges of Churned Customers",
        value=f"${revenue_exposure:,.2f}"
    )

st.divider()


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Churn Overview",
    "🔍 Churn Drivers",
    "👥 Segmentation & Revenue",
    "📋 Customer Data"
])


# ==========================================
# TAB 1: CHURN OVERVIEW
# ==========================================

with tab1:

    st.subheader("Customer Churn Distribution")

    col1, col2 = st.columns(2)

    with col1:

        churn_data = (
            filtered_df["Churn"]
            .value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )

        fig1 = px.pie(
            churn_data,
            names="Churn",
            values="Customers",
            hole=0.55,
            color="Churn",
            color_discrete_map=CHURN_COLORS,
            title="Retained vs Churned Customers"
        )

        fig1.update_layout(
            template=PLOT_TEMPLATE,
            legend_title="Customer Status"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        contract_data = pd.crosstab(
            filtered_df["Contract"],
            filtered_df["Churn"],
            normalize="index"
        ).reset_index()

        contract_data = contract_data.melt(
            id_vars="Contract",
            var_name="Churn",
            value_name="Percentage"
        )

        fig2 = px.bar(
            contract_data,
            x="Contract",
            y="Percentage",
            color="Churn",
            barmode="group",
            color_discrete_map=CHURN_COLORS,
            title="Contract-wise Churn Rate"
        )

        fig2.update_yaxes(tickformat=".0%")

        fig2.update_layout(
            template=PLOT_TEMPLATE,
            yaxis_title="Customer Percentage"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.divider()

    st.subheader("Customer Tenure Analysis")

    fig3 = px.box(
        filtered_df,
        x="Churn",
        y="tenure",
        color="Churn",
        color_discrete_map=CHURN_COLORS,
        title="Customer Tenure by Churn Status"
    )

    fig3.update_layout(template=PLOT_TEMPLATE)

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


# ==========================================
# TAB 2: CHURN DRIVERS
# ==========================================

with tab2:

    st.subheader("Understanding Customer Churn")

    col1, col2 = st.columns(2)

    with col1:

        fig4 = px.histogram(
            filtered_df,
            x="MonthlyCharges",
            color="Churn",
            barmode="overlay",
            opacity=0.7,
            color_discrete_map=CHURN_COLORS,
            title="Monthly Charges Distribution"
        )

        fig4.update_layout(template=PLOT_TEMPLATE)

        st.plotly_chart(
            fig4,
            use_container_width=True
        )

    with col2:

        payment_data = pd.crosstab(
            filtered_df["PaymentMethod"],
            filtered_df["Churn"],
            normalize="index"
        ).reset_index()

        payment_data = payment_data.melt(
            id_vars="PaymentMethod",
            var_name="Churn",
            value_name="Percentage"
        )

        fig5 = px.bar(
            payment_data,
            x="PaymentMethod",
            y="Percentage",
            color="Churn",
            barmode="group",
            color_discrete_map=CHURN_COLORS,
            title="Payment Method-wise Churn Rate"
        )

        fig5.update_yaxes(tickformat=".0%")

        fig5.update_layout(
            template=PLOT_TEMPLATE,
            xaxis_title="Payment Method",
            yaxis_title="Customer Percentage"
        )

        st.plotly_chart(
            fig5,
            use_container_width=True
        )

    st.divider()

    st.subheader("Churn Analysis Summary")

    avg_tenure = filtered_df.groupby(
        "Churn"
    )["tenure"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Overall Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col2.metric(
        "Average Churned Tenure",
        f"{avg_tenure.get('Yes', 0):.1f} months"
    )

    col3.metric(
        "Average Retained Tenure",
        f"{avg_tenure.get('No', 0):.1f} months"
    )


# ==========================================
# TAB 3: CUSTOMER SEGMENTATION & REVENUE
# ==========================================

with tab3:

    st.subheader("Advanced Customer Segmentation")

    filtered_df["CustomerSegment"] = pd.cut(
        filtered_df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "New (0-12 Months)",
            "Growing (13-24 Months)",
            "Established (25-48 Months)",
            "Loyal (49-72 Months)"
        ]
    )

    segment_analysis = filtered_df.groupby(
        "CustomerSegment",
        observed=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    segment_analysis["Churn_Rate"] = (
        segment_analysis["Churned_Customers"]
        / segment_analysis["Total_Customers"].replace(0, float("nan"))
    ) * 100

    col1, col2 = st.columns(2)

    with col1:

        fig6 = px.bar(
            segment_analysis,
            x="CustomerSegment",
            y="Total_Customers",
            title="Customer Distribution by Tenure",
            text_auto=True
        )

        fig6.update_layout(
            template=PLOT_TEMPLATE,
            xaxis_title="Customer Segment",
            yaxis_title="Total Customers"
        )

        st.plotly_chart(
            fig6,
            use_container_width=True
        )

    with col2:

        fig7 = px.bar(
            segment_analysis,
            x="CustomerSegment",
            y="Churn_Rate",
            title="Segment-wise Churn Rate",
            text_auto=".1f"
        )

        fig7.update_layout(
            template=PLOT_TEMPLATE,
            xaxis_title="Customer Segment",
            yaxis_title="Churn Rate (%)"
        )

        st.plotly_chart(
            fig7,
            use_container_width=True
        )

    st.subheader("Segment Details")

    st.dataframe(
        segment_analysis,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Revenue Analysis")

    revenue_analysis = filtered_df.groupby(
        "Churn"
    ).agg(
        Total_Monthly_Revenue=("MonthlyCharges", "sum"),
        Average_Monthly_Charges=("MonthlyCharges", "mean"),
        Customer_Count=("customerID", "count")
    ).reset_index()

    col1, col2 = st.columns(2)

    with col1:

        fig8 = px.bar(
            revenue_analysis,
            x="Churn",
            y="Total_Monthly_Revenue",
            color="Churn",
            color_discrete_map=CHURN_COLORS,
            title="Monthly Charges by Churn Status",
            text_auto=".2s"
        )

        fig8.update_layout(template=PLOT_TEMPLATE)

        st.plotly_chart(
            fig8,
            use_container_width=True
        )

    with col2:

        fig9 = px.bar(
            revenue_analysis,
            x="Churn",
            y="Average_Monthly_Charges",
            color="Churn",
            color_discrete_map=CHURN_COLORS,
            title="Average Monthly Charges",
            text_auto=".2f"
        )

        fig9.update_layout(template=PLOT_TEMPLATE)

        st.plotly_chart(
            fig9,
            use_container_width=True
        )

    st.dataframe(
        revenue_analysis,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 4: CUSTOMER DATA
# ==========================================

with tab4:

    st.subheader("Customer Dataset")

    st.caption(
        "Explore customer records based on the selected filters."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Download Customer Data")

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Filtered Customer Data",
        data=csv_data,
        file_name="churnwatch_customer_data.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# BUSINESS INSIGHTS
# ==========================================

st.divider()

st.header("💡 Business Insights")

contract_rates = filtered_df.groupby(
    "Contract"
)["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

if not contract_rates.empty:

    highest_contract = contract_rates.idxmax()
    highest_rate = contract_rates.max()

    st.info(
        f"**Contract Insight:** {highest_contract} "
        f"has the highest observed churn rate "
        f"at {highest_rate:.2f}%."
    )

if "Yes" in avg_tenure.index and "No" in avg_tenure.index:

    st.info(
        f"**Tenure Insight:** Churned customers have an "
        f"average tenure of {avg_tenure['Yes']:.1f} months, "
        f"compared with {avg_tenure['No']:.1f} months "
        f"for retained customers."
    )

st.info(
    f"**Monthly Charges Exposure:** Churned customers "
    f"account for ${revenue_exposure:,.2f} in monthly charges "
    f"within the selected dataset."
)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Intelligence Platform"
)

st.caption(
    "Built with Python | Streamlit | Pandas | Plotly | MySQL"
)
