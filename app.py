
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
    "Yes": "#F87171",
    "No": "#34D399"
}

PLOT_TEMPLATE = "plotly_dark"

px.defaults.template = PLOT_TEMPLATE


# ==========================================
# PROFESSIONAL DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1 {
    color: #F8FAFC;
    font-weight: 800;
}

/* Main headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Paragraph and captions */
p, label {
    color: #CBD5E1;
}

[data-testid="stCaptionContainer"] {
    color: #94A3B8;
}

/* KPI metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #172338,
        #111C2E
    );
    border: 1px solid #263B55;
    border-radius: 14px;
    padding: 20px 18px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.18);
    transition: all 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #38BDF8;
    transform: translateY(-3px);
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 14px;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-size: 27px;
    font-weight: 750;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #263449;
}

.stTabs [data-baseweb="tab"] {
    color: #94A3B8;
    font-weight: 600;
    padding: 12px 16px;
}

.stTabs [aria-selected="true"] {
    color: #38BDF8 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 9px 16px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #263449 !important;
}

/* Info messages */
[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)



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
# ADVANCED KPI CARDS
# ==========================================

st.subheader("Business Performance Overview")

avg_churned_tenure = (
    churned_customers["tenure"].mean()
    if churn_count > 0 else 0
)

avg_churned_charges = (
    churned_customers["MonthlyCharges"].mean()
    if churn_count > 0 else 0
)

# First row
col1, col2, col3 = st.columns(3)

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

# Second row
col4, col5, col6 = st.columns(3)

with col4:
    st.metric(
        label="Retention Rate",
        value=f"{retention_rate:.2f}%"
    )

with col5:
    st.metric(
        label="Monthly Charges at Risk",
        value=f"${revenue_exposure:,.2f}"
    )

with col6:
    st.metric(
        label="Avg. Churned Tenure",
        value=f"{avg_churned_tenure:.1f} months"
    )

st.caption(
    "Monthly Charges at Risk represents the sum of monthly "
    "charges associated with churned customers, not confirmed "
    "future revenue loss."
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
# CHURN RISK ANALYSIS
# ==========================================

st.divider()

st.header("🎯 Churn Risk Analysis")

st.markdown(
    "Identify customer segments with higher churn rates "
    "to support targeted retention strategies."
)

# Analyze risk by Contract and Internet Service
risk_analysis = filtered_df.groupby(
    ["Contract", "InternetService"]
).agg(
    Total_Customers=("customerID", "count"),
    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),
    Monthly_Charges_at_Risk=(
        "MonthlyCharges",
        lambda x: x[filtered_df.loc[x.index, "Churn"] == "Yes"].sum()
    )
).reset_index()

# Calculate churn percentage
risk_analysis["Churn_Rate"] = (
    risk_analysis["Churned_Customers"]
    / risk_analysis["Total_Customers"].replace(0, float("nan"))
) * 100

# Remove empty segments
risk_analysis = risk_analysis[
    risk_analysis["Total_Customers"] > 0
].copy()

# Sort highest churn rate first
risk_analysis = risk_analysis.sort_values(
    "Churn_Rate",
    ascending=False
)

# Display highest-risk segment
highest_risk = risk_analysis.iloc[0]

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Highest Risk Segment",
        f"{highest_risk['Contract']}"
    )

with col2:
    st.metric(
        "Segment Churn Rate",
        f"{highest_risk['Churn_Rate']:.2f}%"
    )

# Risk analysis chart
fig_risk = px.bar(
    risk_analysis,
    x="Contract",
    y="Churn_Rate",
    color="InternetService",
    barmode="group",
    text_auto=".1f",
    title="Churn Risk by Contract and Internet Service",
    labels={
        "Churn_Rate": "Churn Rate (%)",
        "Contract": "Contract Type",
        "InternetService": "Internet Service"
    }
)

fig_risk.update_layout(
    template=PLOT_TEMPLATE,
    yaxis_title="Churn Rate (%)",
    xaxis_title="Contract Type"
)

st.plotly_chart(
    fig_risk,
    use_container_width=True
)

# Detailed risk table
st.subheader("Customer Segment Risk Details")

st.dataframe(
    risk_analysis,
    use_container_width=True,
    hide_index=True
)

# Business recommendation
st.subheader("💡 Retention Recommendation")

st.info(
    f"The {highest_risk['Contract']} contract segment "
    f"with {highest_risk['InternetService']} internet service "
    f"has the highest observed churn rate of "
    f"{highest_risk['Churn_Rate']:.2f}%. "
    f"Consider reviewing customer experience and retention "
    f"strategies for this segment."
)


# ==========================================
# REVENUE INTELLIGENCE
# ==========================================

st.divider()

st.header("💰 Revenue Intelligence")

st.markdown(
    "Analyze monthly revenue exposure and identify "
    "customer segments that need retention attention."
)

# Revenue analysis by contract
revenue_risk_analysis = filtered_df.groupby(
    "Contract"
).apply(
    lambda group: pd.Series({
        "Total_Customers": len(group),
        "Churned_Customers": (group["Churn"] == "Yes").sum(),
        "Monthly_Revenue": group["MonthlyCharges"].sum(),
        "Revenue_At_Risk": group.loc[
            group["Churn"] == "Yes",
            "MonthlyCharges"
        ].sum()
    }),
    include_groups=False
).reset_index()

revenue_risk_analysis["Churn_Rate"] = (
    revenue_risk_analysis["Churned_Customers"]
    / revenue_risk_analysis["Total_Customers"].replace(0, float("nan"))
) * 100

# Revenue exposure chart
fig_revenue_risk = px.bar(
    revenue_risk_analysis,
    x="Contract",
    y="Revenue_At_Risk",
    color="Contract",
    text_auto=".2s",
    title="Monthly Charges Associated with Churned Customers",
    labels={
        "Revenue_At_Risk": "Monthly Charges at Risk",
        "Contract": "Contract Type"
    }
)

fig_revenue_risk.update_layout(
    template=PLOT_TEMPLATE,
    showlegend=False
)

st.plotly_chart(
    fig_revenue_risk,
    use_container_width=True
)

# Revenue risk table
st.subheader("Contract-wise Revenue Exposure")

st.dataframe(
    revenue_risk_analysis,
    use_container_width=True,
    hide_index=True
)

# Retention opportunity
st.subheader("🎯 Retention Opportunities")

highest_exposure = revenue_risk_analysis.sort_values(
    "Revenue_At_Risk",
    ascending=False
).iloc[0]

st.info(
    f"{highest_exposure['Contract']} customers represent "
    f"the highest monthly charges associated with churned "
    f"customers: ${highest_exposure['Revenue_At_Risk']:,.2f}. "
    f"Consider reviewing retention strategies for this group."
)

st.caption(
    "Revenue at Risk is an estimate based on current monthly "
    "charges of churned customers. It is not actual realized "
    "or future revenue loss."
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
