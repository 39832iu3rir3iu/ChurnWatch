
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_data as load_cleaned_data

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Overview | ChurnWatch",
    page_icon="👥",
    layout="wide"
)


# =====================================
# LOAD CUSTOMER DATA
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
    st.error(f"Unable to load customer data: {error}")
    st.stop()


# =====================================
# DATA PREPARATION
# =====================================

required_columns = [
    "customerID",
    "gender",
    "Contract",
    "Churn",
    "tenure",
    "MonthlyCharges"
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

df["tenure"] = pd.to_numeric(
    df["tenure"], errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)


# =====================================
# PAGE HEADER
# =====================================

st.title("👥 Customer Overview")

st.write(
    "Get a complete overview of customer demographics, "
    "contracts, customer retention and churn performance."
)

st.divider()


# =====================================
# FILTERS
# =====================================

st.sidebar.subheader("Customer Overview Filters")

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

gender_options = sorted(
    df["gender"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Select Contract",
    contract_options,
    default=contract_options
)

selected_gender = st.sidebar.multiselect(
    "Select Gender",
    gender_options,
    default=gender_options
)

filtered_df = df[
    (df["Contract"].isin(selected_contracts)) &
    (df["gender"].isin(selected_gender))
].copy()


# =====================================
# KPI CALCULATIONS
# =====================================

total_customers = len(filtered_df)

churned = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained = filtered_df[
    filtered_df["Churn"] == "No"
]

churn_rate = (
    len(churned) / total_customers * 100
    if total_customers > 0 else 0
)

retention_rate = (
    len(retained) / total_customers * 100
    if total_customers > 0 else 0
)


# =====================================
# KPI CARDS
# =====================================

st.subheader("Customer Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Active Customers",
    f"{len(retained):,}"
)

col3.metric(
    "Churned Customers",
    f"{len(churned):,}"
)

col4.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%"
)

st.divider()


# =====================================
# CUSTOMER DISTRIBUTION
# =====================================

st.subheader("Customer Distribution")

col1, col2 = st.columns(2)

with col1:

    contract_data = (
        filtered_df["Contract"]
        .value_counts()
        .reset_index()
    )

    contract_data.columns = [
        "Contract",
        "Customers"
    ]

    fig1 = px.pie(
        contract_data,
        names="Contract",
        values="Customers",
        hole=0.5,
        title="Customer Distribution by Contract"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )


with col2:

    gender_data = (
        filtered_df["gender"]
        .value_counts()
        .reset_index()
    )

    gender_data.columns = [
        "Gender",
        "Customers"
    ]

    fig2 = px.bar(
        gender_data,
        x="Gender",
        y="Customers",
        color="Gender",
        title="Customer Distribution by Gender",
        text_auto=True
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


# =====================================
# CHURN OVERVIEW
# =====================================

st.divider()

st.subheader("Churn Overview")

col1, col2 = st.columns(2)

with col1:

    churn_data = (
        filtered_df["Churn"]
        .value_counts()
        .reset_index()
    )

    churn_data.columns = [
        "Churn Status",
        "Customers"
    ]

    fig3 = px.pie(
        churn_data,
        names="Churn Status",
        values="Customers",
        hole=0.5,
        title="Retained vs Churned Customers"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


with col2:

    contract_churn = pd.crosstab(
        filtered_df["Contract"],
        filtered_df["Churn"],
        normalize="index"
    ).reset_index()

    contract_churn = contract_churn.melt(
        id_vars="Contract",
        var_name="Churn Status",
        value_name="Churn Percentage"
    )

    fig4 = px.bar(
        contract_churn,
        x="Contract",
        y="Churn Percentage",
        color="Churn Status",
        barmode="group",
        title="Churn Rate by Contract"
    )

    fig4.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig4,
        use_container_width=True
    )


# =====================================
# TENURE ANALYSIS
# =====================================

st.divider()

st.subheader("Customer Tenure Overview")

fig5 = px.histogram(
    filtered_df,
    x="tenure",
    color="Churn",
    nbins=20,
    barmode="overlay",
    title="Customer Tenure Distribution"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)


# =====================================
# CUSTOMER SUMMARY
# =====================================

st.divider()

st.subheader("Customer Summary")

col1, col2 = st.columns(2)

col1.metric(
    "Customer Retention Rate",
    f"{retention_rate:.2f}%"
)

average_tenure = filtered_df["tenure"].mean()

col2.metric(
    "Average Customer Tenure",
    f"{average_tenure:.1f} Months"
    if pd.notna(average_tenure)
    else "N/A"
)


# =====================================
# DATA TABLE
# =====================================

st.divider()

st.subheader("Customer Records")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "ChurnWatch | Customer Overview | "
    "Powered by Python, MySQL, Pandas and Plotly"
)
