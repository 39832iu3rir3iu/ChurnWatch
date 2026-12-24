
import streamlit as st
import pandas as pd
import plotly.express as px
from src.database import load_customers


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="ChurnWatch | Analytics",
    page_icon="📊",
    layout="wide"
)


# =====================================
# LOAD DATA
# =====================================
@st.cache_data(ttl=300)
def load_data():

    df = load_customers()

    return df


df = load_data()

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("📊 ChurnWatch")

st.sidebar.write("Customer Churn Intelligence")

st.sidebar.divider()

st.sidebar.subheader("Dashboard Filters")

contract_filter = st.sidebar.multiselect(
    "Select Contract Type",
    options=df["Contract"].unique(),
    default=list(df["Contract"].unique())
)

internet_filter = st.sidebar.multiselect(
    "Select Internet Service",
    options=df["InternetService"].unique(),
    default=list(df["InternetService"].unique())
)

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    options=df["gender"].unique(),
    default=list(df["gender"].unique())
)


# Apply filters
filtered_df = df[
    (df["Contract"].isin(contract_filter)) &
    (df["InternetService"].isin(internet_filter)) &
    (df["gender"].isin(gender_filter))
]


# =====================================
# DASHBOARD HEADER
# =====================================

st.title("📊 Customer Churn Intelligence Dashboard")

st.write(
    "Analyze customer behaviour, identify churn patterns "
    "and understand potential revenue exposure."
)

st.divider()


# =====================================
# KPI CALCULATIONS
# =====================================

total_customers = len(filtered_df)

churned_customers = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained_customers = filtered_df[
    filtered_df["Churn"] == "No"
]

if total_customers > 0:

    churn_rate = (
        len(churned_customers) / total_customers
    ) * 100

    retention_rate = (
        len(retained_customers) / total_customers
    ) * 100

else:

    churn_rate = 0
    retention_rate = 0


revenue_risk = churned_customers[
    "MonthlyCharges"
].sum()


# =====================================
# KPI CARDS
# =====================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Churned Customers",
    f"{len(churned_customers):,}"
)

col3.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%"
)

col4.metric(
    "Revenue at Risk",
    f"${revenue_risk:,.2f}"
)


st.divider()


# =====================================
# CHART 1: CHURN DISTRIBUTION
# =====================================

st.subheader("Customer Churn Distribution")

if total_customers > 0:

    churn_data = filtered_df["Churn"].value_counts().reset_index()

    churn_data.columns = ["Churn", "Customers"]

    fig1 = px.pie(
        churn_data,
        names="Churn",
        values="Customers",
        hole=0.5,
        title="Churned vs Retained Customers"
    )

    st.plotly_chart(fig1, use_container_width=True)


# =====================================
# CHART 2: CONTRACT ANALYSIS
# =====================================

st.subheader("Contract Type vs Customer Churn")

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
    title="Contract-wise Churn Percentage",
    labels={"Percentage": "Percentage (%)"}
)

fig2.update_yaxes(tickformat=".0%")

st.plotly_chart(fig2, use_container_width=True)


# =====================================
# CHART 3: TENURE ANALYSIS
# =====================================

st.subheader("Customer Tenure Analysis")

fig3 = px.box(
    filtered_df,
    x="Churn",
    y="tenure",
    color="Churn",
    title="Tenure Distribution by Churn Status"
)

st.plotly_chart(fig3, use_container_width=True)


# =====================================
# CHART 4: MONTHLY CHARGES
# =====================================

st.subheader("Monthly Charges Analysis")

fig4 = px.histogram(
    filtered_df,
    x="MonthlyCharges",
    color="Churn",
    barmode="overlay",
    opacity=0.7,
    title="Monthly Charges Distribution"
)

st.plotly_chart(fig4, use_container_width=True)


# =====================================
# CHART 5: PAYMENT METHOD
# =====================================

st.subheader("Payment Method Analysis")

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
    title="Payment Method-wise Churn Rate"
)

fig5.update_yaxes(tickformat=".0%")

st.plotly_chart(fig5, use_container_width=True)


# =====================================
# ADVANCED CUSTOMER SEGMENTATION
# =====================================

st.divider()

st.header("Advanced Customer Segmentation")

# Create customer tenure groups

filtered_df = filtered_df.copy()

filtered_df["CustomerSegment"] = pd.cut(
    filtered_df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "New Customers (0-12 Months)",
        "Growing Customers (13-24 Months)",
        "Established Customers (25-48 Months)",
        "Loyal Customers (49-72 Months)"
    ]
)

# Calculate segment-wise churn rate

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
    segment_analysis["Churned_Customers"] /
    segment_analysis["Total_Customers"].replace(0, float("nan"))
) * 100

col1, col2 = st.columns(2)

with col1:

    st.subheader("Customer Distribution")

    fig6 = px.bar(
        segment_analysis,
        x="CustomerSegment",
        y="Total_Customers",
        title="Customers by Tenure Segment",
        text_auto=True
    )

    fig6.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title="Total Customers"
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )


with col2:

    st.subheader("Segment-wise Churn Rate")

    fig7 = px.bar(
        segment_analysis,
        x="CustomerSegment",
        y="Churn_Rate",
        title="Churn Rate by Customer Segment",
        text_auto=".1f"
    )

    fig7.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title="Churn Rate (%)"
    )

    st.plotly_chart(
        fig7,
        use_container_width=True
    )


st.subheader("Customer Segment Details")

st.dataframe(
    segment_analysis,
    use_container_width=True,
    hide_index=True
)

# =====================================
# REVENUE ANALYSIS
# =====================================

st.divider()

st.header("Revenue Analysis")

revenue_analysis = filtered_df.groupby(
    "Churn"
).agg(
    Total_Monthly_Revenue=(
        "MonthlyCharges",
        "sum"
    ),
    Average_Monthly_Charges=(
        "MonthlyCharges",
        "mean"
    ),
    Customer_Count=(
        "customerID",
        "count"
    )
).reset_index()

col1, col2 = st.columns(2)

with col1:

    fig8 = px.bar(
        revenue_analysis,
        x="Churn",
        y="Total_Monthly_Revenue",
        color="Churn",
        title="Monthly Revenue by Churn Status",
        text_auto=".2s"
    )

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
        title="Average Monthly Charges",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig9,
        use_container_width=True
    )

st.dataframe(
    revenue_analysis,
    use_container_width=True,
    hide_index=True
)

# =====================================
# BUSINESS INSIGHTS
# =====================================

st.divider()

st.subheader("💡 Business Insights")

if total_customers > 0:

    contract_rates = filtered_df.groupby(
        "Contract"
    )["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    if not contract_rates.empty:

        highest_contract = contract_rates.idxmax()

        highest_rate = contract_rates.max()

        st.info(
            f"Contract Insight: {highest_contract} "
            f"customers have the highest churn rate "
            f"({highest_rate:.2f}%)."
        )

    avg_tenure = filtered_df.groupby(
        "Churn"
    )["tenure"].mean()

    if "Yes" in avg_tenure.index and "No" in avg_tenure.index:

        st.info(
            f"Average tenure of churned customers: "
            f"{avg_tenure['Yes']:.1f} months, compared "
            f"with {avg_tenure['No']:.1f} months "
            f"for retained customers."
        )

    st.info(
        f"Estimated monthly revenue exposure: "
        f"${revenue_risk:,.2f}."
    )

else:

    st.warning("No customers match the selected filters.")


# =====================================
# DATA TABLE
# =====================================

st.divider()

st.subheader("Customer Dataset")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# =====================================
# DOWNLOAD CUSTOMER DATA
# =====================================

st.divider()

st.header("Download Customer Data")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Customer Data",
    data=csv_data,
    file_name="churnwatch_customer_data.csv",
    mime="text/csv"
)

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Intelligence System | "
    "Developed using Python, Pandas, Plotly and Streamlit"
)
