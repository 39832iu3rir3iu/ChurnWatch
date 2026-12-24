
import streamlit as st
import pandas as pd
import plotly.express as px


from src.data_loader import load_data as load_cleaned_data


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Segments | ChurnWatch",
    page_icon="👥",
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
    st.error(f"Database error: {error}")
    st.stop()


# =====================================
# DATA VALIDATION
# =====================================

required_columns = [
    "customerID",
    "tenure",
    "MonthlyCharges",
    "Churn",
    "Contract"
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

df = df.dropna(
    subset=["tenure", "MonthlyCharges"]
)


if df.empty:
    st.warning("No valid customer records available.")
    st.stop()


# =====================================
# HEADER
# =====================================

st.title("👥 Customer Segmentation")

st.write(
    "Understand customer behaviour by grouping customers "
    "based on tenure, spending patterns and churn status."
)

st.divider()


# =====================================
# FILTERS
# =====================================

st.sidebar.subheader("Segmentation Filters")

contracts = sorted(
    df["Contract"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Select Contract",
    contracts,
    default=contracts
)

churn_options = sorted(
    df["Churn"].dropna().unique().tolist()
)

selected_churn = st.sidebar.multiselect(
    "Customer Status",
    churn_options,
    default=churn_options
)

filtered_df = df[
    df["Contract"].isin(selected_contracts) &
    df["Churn"].isin(selected_churn)
].copy()


if filtered_df.empty:
    st.warning("No customers match the selected filters.")
    st.stop()


# =====================================
# TENURE SEGMENTATION
# =====================================

filtered_df["Tenure Segment"] = pd.cut(
    filtered_df["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=[
        "New (0-12 Months)",
        "Growing (13-24 Months)",
        "Established (25-48 Months)",
        "Loyal (49+ Months)"
    ]
)


# =====================================
# SPENDING SEGMENTATION
# =====================================

charge_q1 = filtered_df["MonthlyCharges"].quantile(0.33)
charge_q2 = filtered_df["MonthlyCharges"].quantile(0.66)

filtered_df["Spending Segment"] = pd.cut(
    filtered_df["MonthlyCharges"],
    bins=[
        float("-inf"),
        charge_q1,
        charge_q2,
        float("inf")
    ],
    labels=[
        "Low Spending",
        "Medium Spending",
        "High Spending"
    ],
    include_lowest=True
)


# =====================================
# COMBINED CUSTOMER SEGMENT
# =====================================

filtered_df["Customer Segment"] = (
    filtered_df["Tenure Segment"].astype(str)
    + " | "
    + filtered_df["Spending Segment"].astype(str)
)


# =====================================
# KPI CALCULATIONS
# =====================================

total_customers = len(filtered_df)

high_spenders = filtered_df[
    filtered_df["Spending Segment"] == "High Spending"
]

loyal_customers = filtered_df[
    filtered_df["Tenure Segment"] == "Loyal (49+ Months)"
]

churned_customers = filtered_df[
    filtered_df["Churn"] == "Yes"
]

churn_rate = (
    len(churned_customers) / total_customers * 100
)


# =====================================
# KPI DISPLAY
# =====================================

st.subheader("Segmentation Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

c2.metric(
    "High Spending Customers",
    f"{len(high_spenders):,}"
)

c3.metric(
    "Loyal Customers",
    f"{len(loyal_customers):,}"
)

c4.metric(
    "Overall Churn Rate",
    f"{churn_rate:.2f}%"
)


# =====================================
# TENURE SEGMENT ANALYSIS
# =====================================

st.divider()

st.subheader("Customer Distribution by Tenure")

tenure_data = (
    filtered_df["Tenure Segment"]
    .value_counts(sort=False)
    .reset_index()
)

tenure_data.columns = [
    "Tenure Segment",
    "Customers"
]

fig1 = px.bar(
    tenure_data,
    x="Tenure Segment",
    y="Customers",
    color="Tenure Segment",
    text_auto=True,
    title="Customer Distribution Across Tenure Groups"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)


# =====================================
# SPENDING ANALYSIS
# =====================================

st.divider()

st.subheader("Customer Spending Analysis")

spending_data = (
    filtered_df["Spending Segment"]
    .value_counts(sort=False)
    .reset_index()
)

spending_data.columns = [
    "Spending Segment",
    "Customers"
]

fig2 = px.pie(
    spending_data,
    names="Spending Segment",
    values="Customers",
    hole=0.5,
    title="Customer Distribution by Spending"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)


# =====================================
# SEGMENT-WISE CHURN ANALYSIS
# =====================================

st.divider()

st.subheader("Churn Rate Across Customer Segments")

segment_analysis = filtered_df.groupby(
    "Customer Segment",
    observed=False
).agg(
    Total_Customers=("customerID", "count"),

    Churned_Customers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),

    Average_Monthly_Charges=(
        "MonthlyCharges",
        "mean"
    )
).reset_index()

segment_analysis["Churn_Rate"] = (
    segment_analysis["Churned_Customers"] /
    segment_analysis["Total_Customers"].replace(0, float("nan"))
) * 100


fig3 = px.bar(
    segment_analysis,
    x="Customer Segment",
    y="Churn_Rate",
    color="Churn_Rate",
    text_auto=".1f",
    title="Customer Segment-wise Churn Rate"
)

fig3.update_layout(
    xaxis_title="Customer Segment",
    yaxis_title="Churn Rate (%)"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)


# =====================================
# HIGH VALUE CUSTOMERS
# =====================================

st.divider()

st.subheader("High Spending Customer Analysis")

high_value_customers = filtered_df[
    filtered_df["MonthlyCharges"] >= charge_q2
].copy()

high_value_customers = high_value_customers.sort_values(
    by="MonthlyCharges",
    ascending=False
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "High Spending Customers",
        f"{len(high_value_customers):,}"
    )

with col2:

    st.metric(
        "Average Monthly Charges",
        f"${high_value_customers['MonthlyCharges'].mean():,.2f}"
        if not high_value_customers.empty
        else "N/A"
    )


st.write(
    "These customers are in the upper spending group "
    "based on the selected customer population."
)

st.dataframe(
    high_value_customers[
        [
            "customerID",
            "tenure",
            "MonthlyCharges",
            "Contract",
            "Churn"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# =====================================
# SEGMENT SUMMARY
# =====================================

st.divider()

st.subheader("Complete Customer Segment Summary")

st.dataframe(
    segment_analysis.sort_values(
        by="Churn_Rate",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


# =====================================
# BUSINESS OBSERVATIONS
# =====================================

st.divider()

st.subheader("💡 Customer Segment Observations")

highest_churn_segment = segment_analysis.loc[
    segment_analysis["Churn_Rate"].idxmax()
]

st.info(
    f"Highest churn segment: "
    f"{highest_churn_segment['Customer Segment']} "
    f"with {highest_churn_segment['Churn_Rate']:.2f}% churn."
)

st.info(
    f"High spending customer count: "
    f"{len(high_value_customers):,}."
)

st.info(
    f"Loyal customer count: "
    f"{len(loyal_customers):,}."
)


# =====================================
# DOWNLOAD SEGMENT DATA
# =====================================

st.divider()

st.subheader("Download Segment Analysis")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Customer Segments",
    data=csv_data,
    file_name="churnwatch_customer_segments.csv",
    mime="text/csv"
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Segmentation | "
    "Python, MySQL, Pandas and Plotly"
)
