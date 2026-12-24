
import streamlit as st
import pandas as pd
import plotly.express as px

from src.database import load_customers
from src.data_loader import load_data as load_cleaned_data


st.set_page_config(
    page_title="Churn Analysis | ChurnWatch",
    page_icon="📉",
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
        st.warning("No customer records found.")
        st.stop()

except Exception as error:
    st.error(f"Database error: {error}")
    st.stop()


# =====================================
# VALIDATE DATA
# =====================================

required_columns = [
    "Churn",
    "Contract",
    "tenure",
    "MonthlyCharges",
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

df["tenure"] = pd.to_numeric(
    df["tenure"], errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)


# =====================================
# HEADER
# =====================================

st.title("📉 Customer Churn Analysis")

st.write(
    "Analyze customer churn patterns and identify "
    "the factors associated with customer departures."
)

st.divider()


# =====================================
# FILTERS
# =====================================

st.sidebar.subheader("Churn Analysis Filters")

contracts = sorted(
    df["Contract"].dropna().unique().tolist()
)

services = sorted(
    df["InternetService"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    contracts,
    default=contracts
)

selected_services = st.sidebar.multiselect(
    "Internet Service",
    services,
    default=services
)

filtered_df = df[
    df["Contract"].isin(selected_contracts) &
    df["InternetService"].isin(selected_services)
].copy()


# =====================================
# KPI CALCULATIONS
# =====================================

total = len(filtered_df)

churned = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained = filtered_df[
    filtered_df["Churn"] == "No"
]

churn_rate = (
    len(churned) / total * 100
    if total else 0
)

avg_churn_tenure = churned["tenure"].mean()


# =====================================
# KPI DISPLAY
# =====================================

st.subheader("Churn Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", f"{total:,}")
c2.metric("Churned Customers", f"{len(churned):,}")
c3.metric("Churn Rate", f"{churn_rate:.2f}%")

c4.metric(
    "Avg. Churned Tenure",
    f"{avg_churn_tenure:.1f} Months"
    if pd.notna(avg_churn_tenure)
    else "N/A"
)

st.divider()


# =====================================
# CONTRACT ANALYSIS
# =====================================

st.subheader("Contract-wise Churn Analysis")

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
    title="Customer Churn by Contract Type"
)

fig1.update_yaxes(tickformat=".0%")

st.plotly_chart(fig1, use_container_width=True)


# =====================================
# TENURE ANALYSIS
# =====================================

st.divider()

st.subheader("Tenure-wise Churn Analysis")

filtered_df["Tenure Group"] = pd.cut(
    filtered_df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

tenure_data = filtered_df.groupby(
    "Tenure Group",
    observed=False
).agg(
    Total_Customers=("Churn", "count"),
    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    )
).reset_index()

tenure_data["Churn_Rate"] = (
    tenure_data["Churned_Customers"] /
    tenure_data["Total_Customers"].replace(0, float("nan"))
) * 100

fig2 = px.bar(
    tenure_data,
    x="Tenure Group",
    y="Churn_Rate",
    text_auto=".1f",
    title="Churn Rate by Customer Tenure"
)

st.plotly_chart(fig2, use_container_width=True)

st.dataframe(
    tenure_data,
    use_container_width=True,
    hide_index=True
)


# =====================================
# PAYMENT METHOD ANALYSIS
# =====================================

st.divider()

st.subheader("Payment Method vs Churn")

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
    title="Churn by Payment Method"
)

fig3.update_yaxes(tickformat=".0%")

st.plotly_chart(fig3, use_container_width=True)


# =====================================
# INTERNET SERVICE ANALYSIS
# =====================================

st.divider()

st.subheader("Internet Service vs Churn")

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
    title="Churn by Internet Service"
)

fig4.update_yaxes(tickformat=".0%")

st.plotly_chart(fig4, use_container_width=True)


# =====================================
# MONTHLY CHARGES ANALYSIS
# =====================================

st.divider()

st.subheader("Monthly Charges vs Churn")

fig5 = px.box(
    filtered_df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges Distribution by Churn"
)

st.plotly_chart(fig5, use_container_width=True)


# =====================================
# BUSINESS FINDINGS
# =====================================

st.divider()

st.subheader("💡 Churn Findings")

if total > 0:

    contract_rates = (
        filtered_df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    payment_rates = (
        filtered_df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    if not contract_rates.empty:
        st.info(
            f"Contract with highest churn: "
            f"{contract_rates.idxmax()} "
            f"({contract_rates.max():.2f}%)"
        )

    if not payment_rates.empty:
        st.info(
            f"Payment method with highest churn: "
            f"{payment_rates.idxmax()} "
            f"({payment_rates.max():.2f}%)"
        )

    st.info(
        f"Overall churn rate in selected customers: "
        f"{churn_rate:.2f}%"
    )

else:
    st.warning("No customers match the selected filters.")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Analysis | "
    "Python, MySQL, Pandas and Plotly"
)
