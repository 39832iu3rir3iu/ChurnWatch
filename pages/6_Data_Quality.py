
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_raw_data, load_data
from src.data_cleaning import clean_data
from src.data_quality import analyze_data_quality


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Data Quality | ChurnWatch",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Data Quality & Validation")
st.caption(
    "Monitor dataset quality, identify data issues "
    "and evaluate the impact of data cleaning."
)


# -----------------------------------------
# DATA LOADING
# -----------------------------------------

@st.cache_data(ttl=300)
def get_raw_data():
    return load_raw_data()


@st.cache_data(ttl=300)
def get_cleaned_data():
    return clean_data(get_raw_data())


try:
    raw_df = get_raw_data()
    cleaned_df = get_cleaned_data()

    raw_quality = analyze_data_quality(raw_df)
    cleaned_quality = analyze_data_quality(cleaned_df)

except Exception as e:
    st.error(f"Unable to load or analyze data: {e}")
    st.stop()


# -----------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------

def style_chart(fig, height=350):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        font=dict(size=12)
    )
    return fig


def score_status(score):
    if score >= 90:
        return "Excellent"
    elif score >= 75:
        return "Good"
    elif score >= 50:
        return "Needs Improvement"
    return "Poor"


def create_download_csv(df):
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------------------
# OVERVIEW
# -----------------------------------------

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Original Records",
        f"{len(raw_df):,}"
    )

with col2:
    st.metric(
        "Cleaned Records",
        f"{len(cleaned_df):,}",
        delta=f"{len(cleaned_df) - len(raw_df):,}"
    )

with col3:
    st.metric(
        "Original Missing Values",
        f"{raw_quality['missing_count']:,}"
    )

with col4:
    st.metric(
        "Duplicate Records",
        f"{raw_quality['duplicate_records']:,}"
    )


# -----------------------------------------
# QUALITY SCORE
# -----------------------------------------

st.divider()

st.subheader("Overall Data Quality Score")

score = raw_quality["quality_score"]

col1, col2 = st.columns([1, 2])

with col1:
    st.metric(
        "Quality Score",
        f"{score:.2f}/100",
        score_status(score)
    )

    st.progress(int(score) / 100)

with col2:

    score_data = pd.DataFrame({
        "Dimension": [
            "Completeness",
            "Uniqueness",
            "Validity",
            "Consistency"
        ],
        "Score": [
            raw_quality["completeness"],
            raw_quality["uniqueness"],
            raw_quality["validity"],
            raw_quality["consistency"]
        ]
    })

    fig = px.bar(
        score_data,
        x="Dimension",
        y="Score",
        color="Dimension",
        text="Score",
        range_y=[0, 105],
        title="Quality Dimensions"
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )


# -----------------------------------------
# BEFORE VS AFTER CLEANING
# -----------------------------------------

st.divider()

st.subheader("Before vs After Data Cleaning")

comparison = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Missing Values",
        "Duplicate Records",
        "Completeness Score"
    ],
    "Before Cleaning": [
        len(raw_df),
        raw_quality["missing_count"],
        raw_quality["duplicate_records"],
        raw_quality["completeness"]
    ],
    "After Cleaning": [
        len(cleaned_df),
        cleaned_quality["missing_count"],
        cleaned_quality["duplicate_records"],
        cleaned_quality["completeness"]
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Records Removed",
        f"{len(raw_df) - len(cleaned_df):,}"
    )

with col2:
    st.metric(
        "Duplicates Removed",
        f"{raw_quality['duplicate_records'] - cleaned_quality['duplicate_records']:,}"
    )

with col3:
    st.metric(
        "Missing Values Resolved",
        f"{raw_quality['missing_count'] - cleaned_quality['missing_count']:,}"
    )


# -----------------------------------------
# TABS
# -----------------------------------------

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Missing Values",
    "Duplicate Analysis",
    "Business Validation",
    "Data Types",
    "Cleaning Report"
])


# -----------------------------------------
# TAB 1: MISSING VALUES
# -----------------------------------------

with tab1:

    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame({
        "Column": raw_quality["missing_values"].index,
        "Missing Count": raw_quality["missing_values"].values,
        "Missing Percentage": raw_quality["missing_percentage"].values
    })

    missing_df = missing_df[
        missing_df["Missing Count"] > 0
    ].sort_values(
        by="Missing Count",
        ascending=False
    )

    if missing_df.empty:
        st.success("No missing values found in the raw dataset.")

    else:

        fig = px.bar(
            missing_df,
            x="Column",
            y="Missing Count",
            color="Missing Percentage",
            text="Missing Count",
            title="Missing Values by Column"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("#### Records Containing Missing Values")

    if raw_quality["missing_records"].empty:
        st.success("No records with missing values.")

    else:
        st.dataframe(
            raw_quality["missing_records"],
            use_container_width=True
        )

        st.download_button(
            "Download Missing Records",
            create_download_csv(
                raw_quality["missing_records"]
            ),
            file_name="missing_records.csv",
            mime="text/csv"
        )


# -----------------------------------------
# TAB 2: DUPLICATE ANALYSIS
# -----------------------------------------

with tab2:

    st.subheader("Duplicate Record Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Duplicate Records",
            raw_quality["duplicate_records"]
        )

    with col2:
        st.metric(
            "Duplicate Customer IDs",
            raw_quality["duplicate_customer_ids"]
        )

    with col3:
        st.metric(
            "Unique Records",
            len(raw_df) - raw_quality["duplicate_records"]
        )

    duplicate_data = pd.DataFrame({
        "Category": ["Unique Records", "Duplicate Records"],
        "Count": [
            len(raw_df) - raw_quality["duplicate_records"],
            raw_quality["duplicate_records"]
        ]
    })

    fig = px.pie(
        duplicate_data,
        names="Category",
        values="Count",
        title="Unique vs Duplicate Records",
        hole=0.45
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.markdown("#### Duplicate Record Details")

    if raw_quality["duplicate_data"].empty:
        st.success("No duplicate records found.")

    else:
        st.dataframe(
            raw_quality["duplicate_data"],
            use_container_width=True
        )

        st.download_button(
            "Download Duplicate Records",
            create_download_csv(
                raw_quality["duplicate_data"]
            ),
            file_name="duplicate_records.csv",
            mime="text/csv"
        )

    st.markdown("#### Duplicate Customer ID Details")

    if raw_quality["duplicate_customer_data"].empty:
        st.success("No duplicate Customer IDs found.")

    else:
        st.dataframe(
            raw_quality["duplicate_customer_data"],
            use_container_width=True
        )

        st.download_button(
            "Download Duplicate Customer IDs",
            create_download_csv(
                raw_quality["duplicate_customer_data"]
            ),
            file_name="duplicate_customer_ids.csv",
            mime="text/csv"
        )


# -----------------------------------------
# TAB 3: BUSINESS VALIDATION
# -----------------------------------------

with tab3:

    st.subheader("Business Rule Validation")

    business_data = pd.DataFrame({
        "Issue": list(raw_quality["business_issues"].keys()),
        "Invalid Records": list(raw_quality["business_issues"].values())
    })

    numeric_data = pd.DataFrame({
        "Column": list(raw_quality["invalid_numeric_values"].keys()),
        "Invalid Numeric Values": list(raw_quality["invalid_numeric_values"].values())
    })

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Business Rule Issues")

        if business_data.empty:
            st.info("No business validation rules available.")

        else:

            fig = px.bar(
                business_data,
                x="Issue",
                y="Invalid Records",
                color="Issue",
                text="Invalid Records",
                title="Business Validation Issues"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.dataframe(
                business_data,
                use_container_width=True,
                hide_index=True
            )

    with col2:

        st.markdown("#### Numeric Validation")

        if numeric_data.empty:
            st.info("No numeric columns available for validation.")

        else:
            st.dataframe(
                numeric_data,
                use_container_width=True,
                hide_index=True
            )

    st.markdown("#### Invalid Business Records")

    issue_names = list(
        raw_quality["business_issue_records"].keys()
    )

    if issue_names:

        selected_issue = st.selectbox(
            "Select validation issue",
            issue_names
        )

        issue_records = raw_quality[
            "business_issue_records"
        ][selected_issue]

        if issue_records.empty:
            st.success(
                f"No records found for {selected_issue}."
            )

        else:

            st.dataframe(
                issue_records,
                use_container_width=True
            )

            st.download_button(
                "Download Invalid Records",
                create_download_csv(issue_records),
                file_name="invalid_business_records.csv",
                mime="text/csv"
            )

    st.markdown("#### Invalid Numeric Records")

    if raw_quality["invalid_numeric_records"]:

        selected_column = st.selectbox(
            "Select numeric column",
            list(raw_quality["invalid_numeric_records"].keys())
        )

        numeric_records = raw_quality[
            "invalid_numeric_records"
        ][selected_column]

        st.dataframe(
            numeric_records,
            use_container_width=True
        )


# -----------------------------------------
# TAB 4: DATA TYPES
# -----------------------------------------

with tab4:

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": list(raw_quality["data_types"].keys()),
        "Data Type": list(raw_quality["data_types"].values())
    })

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    type_counts = dtype_df["Data Type"].value_counts().reset_index()

    type_counts.columns = ["Data Type", "Count"]

    fig = px.pie(
        type_counts,
        names="Data Type",
        values="Count",
        title="Data Type Distribution"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )


# -----------------------------------------
# TAB 5: CLEANING REPORT
# -----------------------------------------

with tab5:

    st.subheader("Data Cleaning Report")

    report = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Duplicate Records",
            "Missing Values",
            "Completeness"
        ],
        "Before Cleaning": [
            len(raw_df),
            raw_quality["duplicate_records"],
            raw_quality["missing_count"],
            raw_quality["completeness"]
        ],
        "After Cleaning": [
            len(cleaned_df),
            cleaned_quality["duplicate_records"],
            cleaned_quality["missing_count"],
            cleaned_quality["completeness"]
        ]
    })

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Cleaning Summary")

    st.write(
        f"Original dataset contained **{len(raw_df):,} records**."
    )

    st.write(
        f"Cleaned dataset contains **{len(cleaned_df):,} records**."
    )

    st.write(
        f"**{len(raw_df) - len(cleaned_df):,} records** were removed during cleaning."
    )

    st.write(
        f"Original completeness: **{raw_quality['completeness']:.2f}%**"
    )

    st.write(
        f"Cleaned completeness: **{cleaned_quality['completeness']:.2f}%**"
    )

    st.download_button(
        "Download Cleaned Dataset",
        create_download_csv(cleaned_df),
        file_name="cleaned_telco_churn.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Quality Report",
        create_download_csv(report),
        file_name="data_quality_report.csv",
        mime="text/csv"
    )


# -----------------------------------------
# RECOMMENDATIONS
# -----------------------------------------

st.divider()

st.subheader("Data Quality Recommendations")

recommendations = []

if raw_quality["missing_count"] > 0:
    recommendations.append(
        "Investigate missing values and apply suitable imputation or correction strategies."
    )

if raw_quality["duplicate_records"] > 0:
    recommendations.append(
        "Review duplicate records to ensure customer data is not counted multiple times."
    )

if raw_quality["duplicate_customer_ids"] > 0:
    recommendations.append(
        "Investigate duplicate Customer IDs because they may affect customer-level analysis."
    )

if sum(raw_quality["business_issues"].values()) > 0:
    recommendations.append(
        "Review business rule violations before using the dataset for reporting."
    )

if sum(raw_quality["invalid_numeric_values"].values()) > 0:
    recommendations.append(
        "Convert invalid numeric values into appropriate numeric formats after reviewing the source records."
    )

if not recommendations:
    st.success(
        "No issues were detected by the configured validation checks."
    )

else:

    for recommendation in recommendations:
        st.warning(recommendation)


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "ChurnWatch | Data Quality & Validation Module"
)
