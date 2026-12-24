
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.data_quality import analyze_data_quality


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Data Quality | ChurnWatch",
    page_icon="🔍",
    layout="wide"
)


# =====================================
# CHART THEME
# =====================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        title_font_size=17,
        legend_title_text=""
    )

    return fig


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def get_data():

    return load_data(source="mysql")


try:

    df = get_data()

    if df is None or df.empty:

        st.warning("No customer data available.")
        st.stop()

except Exception as error:

    st.error(f"Data loading failed: {error}")
    st.stop()


# =====================================
# DATA QUALITY ANALYSIS
# =====================================

try:

    quality = analyze_data_quality(df)

except Exception as error:

    st.error(f"Data quality analysis failed: {error}")
    st.stop()


# =====================================
# HEADER
# =====================================

st.title("🔍 Data Quality & Validation")

st.write(
    "Monitor dataset reliability through completeness, "
    "duplicate detection, missing values and business "
    "rule validation."
)

st.divider()


# =====================================
# QUALITY STATUS
# =====================================

completeness = float(
    quality.get("completeness", 0)
)

if completeness >= 95:

    quality_status = "Excellent"
    status_message = "Dataset completeness is excellent."

elif completeness >= 80:

    quality_status = "Good"
    status_message = "Dataset completeness is good, but some values need attention."

else:

    quality_status = "Needs Attention"
    status_message = "Dataset has significant missing-value concerns."


st.subheader("Overall Data Quality")

col1, col2 = st.columns([1, 2])

with col1:

    st.metric(
        "Completeness Score",
        f"{completeness:.2f}%"
    )

    st.progress(
        max(0.0, min(completeness / 100, 1.0))
    )

with col2:

    st.markdown(f"### {quality_status}")

    st.info(status_message)

st.divider()


# =====================================
# KPI CARDS
# =====================================

st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Rows",
    f"{quality['total_rows']:,}"
)

c2.metric(
    "Total Columns",
    f"{quality['total_columns']:,}"
)

c3.metric(
    "Completeness",
    f"{completeness:.2f}%"
)

c4.metric(
    "Duplicate Records",
    f"{quality['duplicate_records']:,}"
)


# =====================================
# ANALYSIS TABS
# =====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Missing Values",
    "🔁 Duplicate Analysis",
    "⚠️ Business Validation",
    "📋 Data Types"
])


# =====================================
# TAB 1: MISSING VALUES
# =====================================

with tab1:

    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame({
        "Column": quality["missing_values"].index,
        "Missing Values": quality["missing_values"].values,
        "Missing Percentage": quality["missing_percentage"].values
    })

    missing_df["Missing Values"] = pd.to_numeric(
        missing_df["Missing Values"],
        errors="coerce"
    ).fillna(0)

    missing_df["Missing Percentage"] = pd.to_numeric(
        missing_df["Missing Percentage"],
        errors="coerce"
    ).fillna(0)

    missing_df = missing_df.sort_values(
        "Missing Percentage",
        ascending=False
    )

    missing_columns = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if missing_columns.empty:

        st.success("No missing values detected in the dataset.")

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Columns with Missing Values",
                len(missing_columns)
            )

        with col2:

            st.metric(
                "Total Missing Cells",
                f"{int(missing_df['Missing Values'].sum()):,}"
            )

        fig = px.bar(
            missing_columns,
            x="Column",
            y="Missing Values",
            color="Missing Percentage",
            color_continuous_scale="Reds",
            text_auto=True,
            title="Missing Values by Column"
        )

        st.plotly_chart(
            style_chart(fig, 450),
            use_container_width=True
        )

        fig2 = px.bar(
            missing_columns,
            x="Column",
            y="Missing Percentage",
            color="Missing Percentage",
            color_continuous_scale="Oranges",
            text_auto=".2f",
            title="Missing Value Percentage"
        )

        st.plotly_chart(
            style_chart(fig2, 400),
            use_container_width=True
        )

    st.subheader("Missing Value Details")

    st.dataframe(
        missing_df.round(2),
        use_container_width=True,
        hide_index=True
    )


# =====================================
# TAB 2: DUPLICATE ANALYSIS
# =====================================

with tab2:

    st.subheader("Duplicate Record Analysis")

    total_duplicates = int(
        quality["duplicate_records"]
    )

    duplicate_ids = int(
        quality["duplicate_customer_ids"]
    )

    unique_records = max(
        0,
        len(df) - total_duplicates
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Duplicate Records",
        f"{total_duplicates:,}"
    )

    col3.metric(
        "Duplicate Customer IDs",
        f"{duplicate_ids:,}"
    )

    duplicate_summary = pd.DataFrame({
        "Record Type": [
            "Unique Records",
            "Duplicate Records"
        ],
        "Count": [
            unique_records,
            total_duplicates
        ]
    })

    fig = px.pie(
        duplicate_summary,
        names="Record Type",
        values="Count",
        hole=0.55,
        color="Record Type",
        color_discrete_map={
            "Unique Records": "#16A34A",
            "Duplicate Records": "#DC2626"
        },
        title="Unique vs Duplicate Records"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    if total_duplicates == 0:

        st.success("No duplicate records detected.")

    else:

        st.warning(
            f"{total_duplicates:,} duplicate records "
            "were detected in the dataset."
        )

    st.caption(
        "Duplicate records and duplicate customer IDs are "
        "separate checks and may overlap."
    )


# =====================================
# TAB 3: BUSINESS VALIDATION
# =====================================

with tab3:

    st.subheader("Business Rule Validation")

    business_df = pd.DataFrame(
        list(quality["business_issues"].items()),
        columns=[
            "Validation Rule",
            "Issue Count"
        ]
    )

    business_df["Issue Count"] = pd.to_numeric(
        business_df["Issue Count"],
        errors="coerce"
    ).fillna(0)

    business_df["Issue Count"] = (
        business_df["Issue Count"].astype(int)
    )

    total_issues = int(
        business_df["Issue Count"].sum()
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Validation Rules",
        len(business_df)
    )

    col2.metric(
        "Total Issue Count",
        f"{total_issues:,}"
    )

    if business_df.empty:

        st.info("No business validation rules were returned.")

    else:

        fig = px.bar(
            business_df,
            x="Validation Rule",
            y="Issue Count",
            color="Issue Count",
            color_continuous_scale="Reds",
            text_auto=True,
            title="Business Rule Violations"
        )

        st.plotly_chart(
            style_chart(fig, 450),
            use_container_width=True
        )

        st.dataframe(
            business_df,
            use_container_width=True,
            hide_index=True
        )

    if total_issues == 0:

        st.success(
            "No issues were detected by the configured "
            "business validation checks."
        )

    else:

        st.warning(
            f"{total_issues:,} validation issues detected. "
            "Review the affected rules."
        )


# =====================================
# TAB 4: DATA TYPES
# =====================================

with tab4:

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame(
        list(quality["data_types"].items()),
        columns=[
            "Column",
            "Data Type"
        ]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Columns",
        len(dtype_df)
    )

    col2.metric(
        "Data Types",
        dtype_df["Data Type"].nunique()
    )

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    type_summary = (
        dtype_df["Data Type"]
        .value_counts()
        .reset_index()
    )

    type_summary.columns = [
        "Data Type",
        "Column Count"
    ]

    fig = px.pie(
        type_summary,
        names="Data Type",
        values="Column Count",
        hole=0.5,
        title="Distribution of Column Data Types"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )



# =====================================
# QUALITY RECOMMENDATIONS
# =====================================

st.divider()

st.subheader("🎯 Data Quality Recommendations")

recommendations = []

total_duplicates = int(
    quality["duplicate_records"]
)

total_issues = sum(
    pd.to_numeric(
        pd.Series(list(quality["business_issues"].values())),
        errors="coerce"
    ).fillna(0)
)

if completeness < 100:

    recommendations.append(
        "Review missing values and decide whether they "
        "should be corrected, imputed or retained."
    )

if total_duplicates > 0:

    recommendations.append(
        f"Investigate {total_duplicates:,} duplicate records "
        "before performing customer-level analysis."
    )

if total_issues > 0:

    recommendations.append(
        f"Review the {int(total_issues):,} business validation "
        "issues identified in the dataset."
    )

if not recommendations:

    st.success(
        "No immediate data quality concerns were identified "
        "by the configured checks."
    )

else:

    for recommendation in recommendations:

        st.info(recommendation)


# =====================================
# DOWNLOAD QUALITY REPORT
# =====================================

st.divider()

st.subheader("📥 Download Data Quality Report")

report_data = missing_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Missing Values Report (CSV)",
    data=report_data,
    file_name="ChurnWatch_Data_Quality.csv",
    mime="text/csv",
    key="download_quality_report"
)

full_report = pd.DataFrame({
    "Metric": [
        "Total Rows",
        "Total Columns",
        "Completeness",
        "Duplicate Records",
        "Duplicate Customer IDs"
    ],
    "Value": [
        quality["total_rows"],
        quality["total_columns"],
        f"{completeness:.2f}%",
        quality["duplicate_records"],
        quality["duplicate_customer_ids"]
    ]
})

st.download_button(
    label="Download Quality Summary (CSV)",
    data=full_report.to_csv(index=False).encode("utf-8"),
    file_name="ChurnWatch_Quality_Summary.csv",
    mime="text/csv",
    key="download_quality_summary"
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Data Quality & Validation | "
    "Python, MySQL, Pandas, Plotly and Streamlit"
)

