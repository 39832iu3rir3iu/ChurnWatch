
import streamlit as st
import pandas as pd
import plotly.express as px


from src.dataset_manager import get_active_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Data Quality | ChurnWatch",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Data Quality & Validation")
st.caption(
    "Monitor dataset quality, identify data issues "
    "and review data consistency."
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def style_chart(fig, height=350):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=50, b=25),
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


def create_download_csv(data):

    return data.to_csv(
        index=False
    ).encode("utf-8-sig")


def calculate_quality(df, id_column=None):

    df = df.copy()

    # Treat whitespace-only strings as missing.
    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[column] = df[column].replace(
            r"^\s*$",
            pd.NA,
            regex=True
        )

    total_cells = df.shape[0] * df.shape[1]

    missing_values = df.isna().sum()

    missing_count = int(missing_values.sum())

    missing_percentage = (
        missing_values / len(df) * 100
        if len(df) > 0
        else pd.Series(0, index=df.columns)
    )

    completeness = (
        (1 - missing_count / total_cells) * 100
        if total_cells > 0
        else 0
    )

    duplicate_data = df[
        df.duplicated(keep=False)
    ].copy()

    duplicate_records = int(
        df.duplicated().sum()
    )

    unique_records = len(df) - duplicate_records

    uniqueness = (
        unique_records / len(df) * 100
        if len(df) > 0
        else 0
    )

    # ID duplication is only checked when a mapped ID exists.
    duplicate_customer_data = pd.DataFrame()

    duplicate_customer_ids = 0

    if id_column and id_column in df.columns:

        valid_ids = df[
            df[id_column].notna()
        ]

        duplicate_customer_data = valid_ids[
            valid_ids[id_column].duplicated(keep=False)
        ].copy()

        duplicate_customer_ids = int(
            valid_ids[id_column].duplicated().sum()
        )

    # Detect numeric-looking columns that contain
    # values which cannot be converted to numbers.
    invalid_numeric_values = {}
    invalid_numeric_records = {}

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        values = df[column].dropna()

        if values.empty:
            continue

        converted = pd.to_numeric(
            values,
            errors="coerce"
        )

        numeric_ratio = converted.notna().mean()

        # Only inspect columns that appear mostly numeric.
        if 0.50 <= numeric_ratio < 1:

            invalid_mask = converted.isna()

            invalid_values = values[invalid_mask]

            invalid_numeric_values[column] = len(
                invalid_values
            )

            invalid_numeric_records[column] = df.loc[
                invalid_values.index
            ].copy()

    # Generic consistency checks.
    whitespace_issues = {}

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        original = df[column].dropna().astype(str)

        count = int(
            original.ne(original.str.strip()).sum()
        )

        if count > 0:
            whitespace_issues[column] = count

    invalid_numeric_count = sum(
        invalid_numeric_values.values()
    )

    # Validity is based on detectable numeric-format issues.
    validity = (
        max(
            0,
            100 - (
                invalid_numeric_count
                / max(total_cells, 1)
                * 100
            )
        )
    )

    consistency_issue_count = sum(
        whitespace_issues.values()
    )

    consistency = max(
        0,
        100 - (
            consistency_issue_count
            / max(total_cells, 1)
            * 100
        )
    )

    quality_score = (
        completeness
        + uniqueness
        + validity
        + consistency
    ) / 4

    missing_records = df[
        df.isna().any(axis=1)
    ].copy()

    business_issues = {}

    business_issue_records = {}

    if duplicate_customer_ids > 0:

        business_issues["Duplicate mapped IDs"] = (
            duplicate_customer_ids
        )

        business_issue_records["Duplicate mapped IDs"] = (
            duplicate_customer_data
        )

    if consistency_issue_count > 0:

        business_issues["Whitespace inconsistencies"] = (
            consistency_issue_count
        )

        business_issue_records[
            "Whitespace inconsistencies"
        ] = df.loc[
            df.index.isin(
                [
                    index
                    for column in whitespace_issues
                    for index in df.index[
                        df[column].notna()
                        & df[column].astype(str).str.strip().ne(
                            df[column].astype(str)
                        )
                    ]
                ]
            )
        ].copy()

    return {
        "missing_count": missing_count,
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "missing_records": missing_records,

        "duplicate_records": duplicate_records,
        "duplicate_data": duplicate_data,

        "duplicate_customer_ids": duplicate_customer_ids,
        "duplicate_customer_data": duplicate_customer_data,

        "unique_records": unique_records,

        "completeness": completeness,
        "uniqueness": uniqueness,
        "validity": validity,
        "consistency": consistency,
        "quality_score": quality_score,

        "invalid_numeric_values": invalid_numeric_values,
        "invalid_numeric_records": invalid_numeric_records,

        "business_issues": business_issues,
        "business_issue_records": business_issue_records,

        "whitespace_issues": whitespace_issues,

        "data_types": df.dtypes.astype(str).to_dict()
    }


# ==========================================
# LOAD ACTIVE DATASET
# ==========================================

try:

    df, config = get_active_dataset()

except Exception as error:

    st.error(
        f"Unable to load the active dataset: {error}"
    )

    st.stop()


if df is None or df.empty:

    st.warning(
        "Please select a dataset from the Home page first."
    )

    st.stop()


if config is None:

    st.error(
        "Dataset configuration is unavailable. "
        "Please reselect your dataset."
    )

    st.stop()


df = df.copy()

dataset_name = config.get(
    "dataset_name",
    "Active Dataset"
)

dataset_key = config.get(
    "dataset_key",
    "default"
)

id_column = config.get("id_column")

st.caption(f"Active Dataset: {dataset_name}")
st.caption(f"Records: {len(df):,} | Columns: {len(df.columns):,}")


# ==========================================
# QUALITY ANALYSIS
# ==========================================

quality = calculate_quality(
    df,
    id_column
)

raw_df = df.copy()

# Non-destructive normalization preview.
# No automatic row deletion or imputation.
cleaned_df = df.copy()

for column in cleaned_df.select_dtypes(
    include=["object", "string"]
).columns:

    cleaned_df[column] = (
        cleaned_df[column]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

cleaned_quality = calculate_quality(
    cleaned_df,
    id_column
)


# ==========================================
# OVERVIEW
# ==========================================

st.divider()

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{len(raw_df):,}"
)

col2.metric(
    "Total Columns",
    f"{len(raw_df.columns):,}"
)

col3.metric(
    "Missing Values",
    f"{quality['missing_count']:,}"
)

col4.metric(
    "Duplicate Records",
    f"{quality['duplicate_records']:,}"
)


# ==========================================
# QUALITY SCORE
# ==========================================

st.divider()

st.subheader("Overall Data Quality Score")

score = quality["quality_score"]

col1, col2 = st.columns([1, 2])

with col1:

    st.metric(
        "Quality Score",
        f"{score:.2f}/100",
        score_status(score)
    )

    st.progress(
        min(max(score / 100, 0), 1)
    )

with col2:

    score_data = pd.DataFrame({
        "Dimension": [
            "Completeness",
            "Uniqueness",
            "Validity",
            "Consistency"
        ],
        "Score": [
            quality["completeness"],
            quality["uniqueness"],
            quality["validity"],
            quality["consistency"]
        ]
    })

    fig = px.bar(
        score_data,
        x="Dimension",
        y="Score",
        color="Dimension",
        text="Score",
        range_y=[0, 105],
        title="Data Quality Dimensions"
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

st.caption(
    "The quality score is a general indicator based on "
    "completeness, exact duplicate rows, numeric-format "
    "issues and whitespace consistency. It is not a "
    "domain-specific compliance score."
)


# ==========================================
# NORMALIZATION PREVIEW
# ==========================================

st.divider()

st.subheader("Data Normalization Preview")

st.info(
    "The dataset manager may already clean uploaded data during loading. "
    "Therefore, this page compares the active dataset with a non-destructive "
    "normalization preview. It does not claim to recover the original raw file."
)

comparison = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Missing Values",
        "Duplicate Records",
        "Completeness Score"
    ],
    "Active Dataset": [
        len(raw_df),
        quality["missing_count"],
        quality["duplicate_records"],
        quality["completeness"]
    ],
    "Normalization Preview": [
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

col1.metric(
    "Records Changed",
    "0",
    help="No records are automatically removed."
)

col2.metric(
    "Duplicate Rows",
    f"{quality['duplicate_records']:,}"
)

col3.metric(
    "Missing Values",
    f"{quality['missing_count']:,}"
)


# ==========================================
# TABS
# ==========================================

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Missing Values",
    "Duplicate Analysis",
    "Validation Checks",
    "Data Types",
    "Cleaning Report"
])


# ==========================================
# TAB 1: MISSING VALUES
# ==========================================

with tab1:

    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame({
        "Column": quality["missing_values"].index,
        "Missing Count": quality["missing_values"].values,
        "Missing Percentage": quality["missing_percentage"].values
    })

    missing_df = missing_df[
        missing_df["Missing Count"] > 0
    ].sort_values(
        "Missing Count",
        ascending=False
    )

    if missing_df.empty:

        st.success(
            "No missing values found."
        )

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

    if quality["missing_records"].empty:

        st.success(
            "No records containing missing values."
        )

    else:

        st.dataframe(
            quality["missing_records"],
            use_container_width=True
        )

        st.download_button(
            "Download Missing Records",
            create_download_csv(
                quality["missing_records"]
            ),
            file_name="missing_records.csv",
            mime="text/csv",
            key=f"missing_download_{dataset_key}"
        )


# ==========================================
# TAB 2: DUPLICATE ANALYSIS
# ==========================================

with tab2:

    st.subheader("Duplicate Record Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Duplicate Records",
        quality["duplicate_records"]
    )

    col2.metric(
        "Unique Records",
        quality["unique_records"]
    )

    col3.metric(
        "Duplicate Mapped IDs",
        quality["duplicate_customer_ids"]
    )

    duplicate_data = pd.DataFrame({
        "Category": [
            "Unique Records",
            "Duplicate Records"
        ],
        "Count": [
            quality["unique_records"],
            quality["duplicate_records"]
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

    if quality["duplicate_data"].empty:

        st.success(
            "No exact duplicate records found."
        )

    else:

        st.dataframe(
            quality["duplicate_data"],
            use_container_width=True
        )

        st.download_button(
            "Download Duplicate Records",
            create_download_csv(
                quality["duplicate_data"]
            ),
            file_name="duplicate_records.csv",
            mime="text/csv",
            key=f"duplicate_download_{dataset_key}"
        )

    st.markdown("#### Duplicate ID Details")

    if not id_column:

        st.info(
            "No ID column is mapped. ID duplication checks are unavailable."
        )

    elif quality["duplicate_customer_data"].empty:

        st.success(
            f"No duplicate values found in mapped ID column: {id_column}."
        )

    else:

        st.dataframe(
            quality["duplicate_customer_data"],
            use_container_width=True
        )

        st.download_button(
            "Download Duplicate IDs",
            create_download_csv(
                quality["duplicate_customer_data"]
            ),
            file_name="duplicate_ids.csv",
            mime="text/csv",
            key=f"id_duplicate_download_{dataset_key}"
        )

    st.caption(
        "Repeated IDs are flagged for review, not automatically deleted. "
        "They may be valid in transaction-based datasets."
    )


# ==========================================
# TAB 3: VALIDATION CHECKS
# ==========================================

with tab3:

    st.subheader("Data Validation Checks")

    st.markdown("#### Numeric Format Validation")

    numeric_data = pd.DataFrame({
        "Column": list(
            quality["invalid_numeric_values"].keys()
        ),
        "Invalid Numeric Values": list(
            quality["invalid_numeric_values"].values()
        )
    })

    if numeric_data.empty:

        st.success(
            "No suspicious numeric-format columns detected."
        )

    else:

        st.dataframe(
            numeric_data,
            use_container_width=True,
            hide_index=True
        )

        selected_column = st.selectbox(
            "Select a column to inspect",
            list(
                quality["invalid_numeric_records"].keys()
            ),
            key=f"numeric_issue_{dataset_key}"
        )

        numeric_records = quality[
            "invalid_numeric_records"
        ][selected_column]

        st.dataframe(
            numeric_records,
            use_container_width=True
        )

        st.download_button(
            "Download Numeric Validation Records",
            create_download_csv(numeric_records),
            file_name="numeric_validation_records.csv",
            mime="text/csv",
            key=f"numeric_download_{dataset_key}"
        )

    st.markdown("#### Consistency Checks")

    if not quality["whitespace_issues"]:

        st.success(
            "No leading or trailing whitespace detected."
        )

    else:

        whitespace_df = pd.DataFrame({
            "Column": list(
                quality["whitespace_issues"].keys()
            ),
            "Whitespace Issues": list(
                quality["whitespace_issues"].values()
            )
        })

        st.dataframe(
            whitespace_df,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("#### Business Validation")

    if quality["business_issues"]:

        business_df = pd.DataFrame({
            "Issue": list(
                quality["business_issues"].keys()
            ),
            "Affected Records": list(
                quality["business_issues"].values()
            )
        })

        st.dataframe(
            business_df,
            use_container_width=True,
            hide_index=True
        )

        issue_names = list(
            quality["business_issue_records"].keys()
        )

        selected_issue = st.selectbox(
            "Select an issue",
            issue_names,
            key=f"business_issue_{dataset_key}"
        )

        st.dataframe(
            quality["business_issue_records"][selected_issue],
            use_container_width=True
        )

    else:

        st.info(
            "No issues were detected by the generic validation checks."
        )

    st.caption(
        "Domain-specific validation rules, such as valid transaction amounts "
        "or permitted age ranges, require confirmation of the dataset's business context."
    )


# ==========================================
# TAB 4: DATA TYPES
# ==========================================

with tab4:

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": list(
            quality["data_types"].keys()
        ),
        "Data Type": list(
            quality["data_types"].values()
        )
    })

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    type_counts = (
        dtype_df["Data Type"]
        .value_counts()
        .reset_index()
    )

    type_counts.columns = [
        "Data Type",
        "Count"
    ]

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

    st.markdown("#### Column Summary")

    summary_df = pd.DataFrame({
        "Column": df.columns,
        "Non-Missing Values": df.notna().sum().values,
        "Missing Values": df.isna().sum().values,
        "Unique Values": df.nunique(dropna=True).values,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 5: CLEANING REPORT
# ==========================================

with tab5:

    st.subheader("Data Quality Report")

    report = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Total Columns",
            "Duplicate Records",
            "Missing Values",
            "Completeness",
            "Uniqueness",
            "Validity",
            "Consistency",
            "Overall Quality Score"
        ],
        "Value": [
            len(df),
            len(df.columns),
            quality["duplicate_records"],
            quality["missing_count"],
            round(quality["completeness"], 2),
            round(quality["uniqueness"], 2),
            round(quality["validity"], 2),
            round(quality["consistency"], 2),
            round(quality["quality_score"], 2)
        ]
    })

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Analysis Summary")

    st.write(
        f"Active dataset contains **{len(df):,} records**."
    )

    st.write(
        f"Total missing values: **{quality['missing_count']:,}**."
    )

    st.write(
        f"Exact duplicate records: **{quality['duplicate_records']:,}**."
    )

    st.write(
        f"Overall data quality score: **{quality['quality_score']:.2f}/100**."
    )

    st.download_button(
        "Download Quality Report",
        create_download_csv(report),
        file_name="data_quality_report.csv",
        mime="text/csv",
        key=f"quality_report_{dataset_key}"
    )

    st.download_button(
        "Download Active Dataset",
        create_download_csv(df),
        file_name="active_dataset.csv",
        mime="text/csv",
        key=f"active_dataset_download_{dataset_key}"
    )

    st.download_button(
        "Download Normalization Preview",
        create_download_csv(cleaned_df),
        file_name="normalized_dataset_preview.csv",
        mime="text/csv",
        key=f"normalized_download_{dataset_key}"
    )


# ==========================================
# RECOMMENDATIONS
# ==========================================

st.divider()

st.subheader("Data Quality Recommendations")

recommendations = []

if quality["missing_count"] > 0:

    recommendations.append(
        "Investigate missing values and choose suitable "
        "imputation or correction strategies."
    )

if quality["duplicate_records"] > 0:

    recommendations.append(
        "Review exact duplicate rows before deciding whether "
        "they should be removed."
    )

if quality["duplicate_customer_ids"] > 0:

    recommendations.append(
        "Investigate repeated values in the mapped ID column. "
        "Repeated IDs may be valid for transaction datasets."
    )

if quality["invalid_numeric_values"]:

    recommendations.append(
        "Review suspicious numeric-format values before "
        "using those columns in calculations."
    )

if quality["whitespace_issues"]:

    recommendations.append(
        "Trim unnecessary leading and trailing whitespace "
        "from text columns."
    )

if not recommendations:

    st.success(
        "No issues were detected by the configured generic checks."
    )

else:

    for recommendation in recommendations:

        st.warning(recommendation)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Universal Data Quality & Validation Module"
)
