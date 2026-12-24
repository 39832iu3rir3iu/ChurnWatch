
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.data_quality import analyze_data_quality


st.set_page_config(
    page_title="Data Quality | ChurnWatch",
    page_icon="🔍",
    layout="wide"
)

st.title("Data Quality & Validation")

st.write(
    "Monitor dataset completeness, duplicate records, "
    "missing values and business rule violations."
)

st.divider()


@st.cache_data(ttl=300)
def get_data():
    return load_data(source="mysql")


try:
    df = get_data()

    if df.empty:
        st.warning("No customer data available.")
        st.stop()

except Exception as error:
    st.error(f"Data loading failed: {error}")
    st.stop()


quality = analyze_data_quality(df)


# KPI Cards
st.subheader("Data Quality Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Rows", f"{quality['total_rows']:,}")
c2.metric("Total Columns", quality["total_columns"])
c3.metric("Completeness", f"{quality['completeness']:.2f}%")
c4.metric("Duplicate Records", quality["duplicate_records"])


# Missing Values
st.divider()

st.subheader("Missing Value Analysis")

missing_df = pd.DataFrame({
    "Column": quality["missing_values"].index,
    "Missing Values": quality["missing_values"].values,
    "Missing Percentage": quality["missing_percentage"].values
})

missing_df = missing_df.sort_values(
    "Missing Values",
    ascending=False
)

st.dataframe(
    missing_df,
    use_container_width=True,
    hide_index=True
)

fig = px.bar(
    missing_df,
    x="Column",
    y="Missing Values",
    title="Missing Values by Column"
)

st.plotly_chart(fig, use_container_width=True)


# Duplicate Analysis
st.divider()

st.subheader("Duplicate Record Analysis")

st.write(
    f"Duplicate records: {quality['duplicate_records']}"
)

st.write(
    f"Duplicate customer IDs: "
    f"{quality['duplicate_customer_ids']}"
)


# Business Validation
st.divider()

st.subheader("Business Rule Validation")

business_df = pd.DataFrame(
    list(quality["business_issues"].items()),
    columns=["Validation Rule", "Issue Count"]
)

st.dataframe(
    business_df,
    use_container_width=True,
    hide_index=True
)


# Data Types
st.divider()

st.subheader("Column Data Types")

dtype_df = pd.DataFrame(
    list(quality["data_types"].items()),
    columns=["Column", "Data Type"]
)

st.dataframe(
    dtype_df,
    use_container_width=True,
    hide_index=True
)


# Download Quality Report
st.divider()

report_data = missing_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Data Quality Report",
    data=report_data,
    file_name="ChurnWatch_Data_Quality.csv",
    mime="text/csv"
)


st.caption("ChurnWatch | Data Quality & Validation")
