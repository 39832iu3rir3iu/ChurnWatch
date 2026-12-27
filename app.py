
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import render_dataset_selector


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ChurnWatch | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PLOT_TEMPLATE = "plotly_dark"
px.defaults.template = PLOT_TEMPLATE

CHURN_COLORS = {
    "Churned": "#F87171",
    "Retained": "#34D399"
}


# ==========================================
# PROFESSIONAL DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}
p, label {
    color: #CBD5E1;
}
[data-testid="stCaptionContainer"] {
    color: #94A3B8;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172338, #111C2E);
    border: 1px solid #263B55;
    border-radius: 14px;
    padding: 20px 18px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.18);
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
}
[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}
hr {
    border-color: #263449 !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_number(value):
    return f"{value:,.0f}"


def is_numeric_column(data, column):
    return (
        column is not None
        and column in data.columns
        and pd.api.types.is_numeric_dtype(data[column])
    )


def safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0

    return (numerator / denominator) * 100


def make_churn_summary(data):
    """Return records having valid mapped target labels."""

    if "_churn_flag" not in data.columns:
        return pd.DataFrame()

    valid = data[
        data["_churn_flag"].notna()
    ].copy()

    valid["_churn_status"] = valid["_churn_flag"].map({
        1: "Churned",
        0: "Retained"
    })

    return valid


def show_empty_chart_message(message):
    st.info(message)


def make_category_analysis(data, category_column):
    """Calculate positive target rate by category."""

    if category_column not in data.columns:
        return pd.DataFrame()

    valid = make_churn_summary(data)

    if valid.empty:
        return pd.DataFrame()

    result = valid.groupby(
        category_column,
        dropna=False
    ).agg(
        Total_Records=("_churn_flag", "count"),
        Churned_Records=("_churn_flag", "sum")
    ).reset_index()

    result["Churn_Rate"] = (
        result["Churned_Records"]
        / result["Total_Records"].replace(0, float("nan"))
    ) * 100

    return result.sort_values(
        "Churn_Rate",
        ascending=False
    )


# ==========================================
# LOAD ACTIVE DATASET
# ==========================================

st.sidebar.title("📊 ChurnWatch")
st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")
st.sidebar.divider()

try:
    df, config = render_dataset_selector()

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

if df is None or df.empty:
    st.warning("No dataset is currently available.")
    st.stop()

df = df.copy()

config = config or {}

dataset_name = config.get(
    "dataset_name",
    "Active Dataset"
)

dataset_key = str(
    config.get("dataset_key", "default")
)

target_column = config.get("target_column")
positive_label = config.get("positive_label")
category_column = config.get("category_column")
duration_column = config.get("duration_column")
financial_column = config.get("financial_column")
id_column = config.get("id_column")

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and positive_label is not None
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)


# ==========================================
# SIDEBAR: DYNAMIC FILTERS
# ==========================================

st.sidebar.subheader("Dashboard Filters")
st.sidebar.caption("Filters are generated from the active dataset.")

filtered_df = df.copy()
filter_columns = []

excluded_columns = {
    target_column,
    id_column,
    "_churn_flag",
    "_churn_status"
}

if category_column and category_column in df.columns:
    filter_columns.append(category_column)

for column in df.select_dtypes(
    include=["object", "category", "bool"]
).columns:

    if column in excluded_columns or column in filter_columns:
        continue

    if df[column].nunique(dropna=True) <= 30:
        filter_columns.append(column)

filter_columns = filter_columns[:4]

filter_keys = []

for column in filter_columns:

    options = sorted(
        df[column].dropna().unique().tolist(),
        key=lambda value: str(value)
    )

    if not options:
        continue

    filter_key = f"home_filter_{dataset_key}_{column}"
    filter_keys.append(filter_key)

    selected = st.sidebar.multiselect(
        f"Filter: {column}",
        options=options,
        default=options,
        key=filter_key
    )

    filtered_df = filtered_df[
        filtered_df[column].isin(selected)
    ]

st.sidebar.divider()

if st.sidebar.button(
    "Reset Filters",
    use_container_width=True,
    key=f"reset_home_filters_{dataset_key}"
):

    for key in filter_keys:
        st.session_state.pop(key, None)

    st.rerun()

st.sidebar.caption(
    "ChurnWatch | Universal Churn Analytics"
)


# ==========================================
# HEADER
# ==========================================

st.title("📊 ChurnWatch")
st.subheader("Customer & Business Intelligence Dashboard")

st.markdown(
    "Explore dataset patterns, understand churn behaviour, "
    "and identify business segments that may need attention."
)

st.caption(
    f"Active Dataset: **{dataset_name}**  |  "
    f"Showing {len(filtered_df):,} of {len(df):,} records"
)

st.divider()

if filtered_df.empty:
    st.warning(
        "No records match the selected filters. "
        "Please change your filters."
    )
    st.stop()


# ==========================================
# GENERAL DATASET KPIs
# ==========================================

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Records",
        format_number(len(filtered_df))
    )

with col2:
    st.metric(
        "Total Columns",
        format_number(len(filtered_df.columns))
    )

with col3:
    duplicate_count = int(
        filtered_df.duplicated().sum()
    )

    st.metric(
        "Duplicate Records",
        format_number(duplicate_count)
    )


# ==========================================
# CHURN KPIs
# ==========================================

valid_df = pd.DataFrame()
churned_df = pd.DataFrame()
retained_df = pd.DataFrame()

if has_churn_target:

    valid_df = make_churn_summary(filtered_df)

    churned_df = valid_df[
        valid_df["_churn_flag"] == 1
    ]

    retained_df = valid_df[
        valid_df["_churn_flag"] == 0
    ]

    total_labeled = len(valid_df)
    churn_count = len(churned_df)
    retained_count = len(retained_df)

    churn_rate = safe_percentage(
        churn_count,
        total_labeled
    )

    retention_rate = safe_percentage(
        retained_count,
        total_labeled
    )

    st.divider()
    st.subheader("Business Performance Overview")

    kpi_columns = st.columns(4)

    kpi_columns[0].metric(
        "Records with Churn Labels",
        format_number(total_labeled)
    )

    kpi_columns[1].metric(
        "Churned Records",
        format_number(churn_count)
    )

    kpi_columns[2].metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    kpi_columns[3].metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    optional_kpis = []

    if is_numeric_column(filtered_df, financial_column):

        amount_at_risk = pd.to_numeric(
            churned_df[financial_column],
            errors="coerce"
        ).sum()

        optional_kpis.append((
            f"Churned {financial_column}",
            f"{amount_at_risk:,.2f}"
        ))

    if is_numeric_column(filtered_df, duration_column):

        avg_duration = pd.to_numeric(
            churned_df[duration_column],
            errors="coerce"
        ).mean()

        if pd.notna(avg_duration):

            optional_kpis.append((
                f"Avg. Churned {duration_column}",
                f"{avg_duration:,.2f}"
            ))

    if optional_kpis:

        st.write("")

        optional_columns = st.columns(
            len(optional_kpis)
        )

        for index, (label, value) in enumerate(optional_kpis):
            optional_columns[index].metric(
                label,
                value
            )

    st.caption(
        "Churn rate is calculated only from records with valid "
        "binary churn labels. Optional financial and duration "
        "metrics depend on the selected column mappings."
    )

else:

    st.divider()

    st.info(
        "This dataset does not currently have a configured valid "
        "binary churn target. General dataset analytics are available, "
        "but churn-specific KPIs and charts are hidden."
    )


# ==========================================
# DASHBOARD TABS
# ==========================================

if has_churn_target:

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Churn Overview",
        "🔍 Churn Drivers",
        "👥 Segmentation & Risk",
        "📋 Dataset"
    ])

else:

    tab4 = st.tabs(["📋 Dataset"])[0]

    tab1 = None
    tab2 = None
    tab3 = None


# ==========================================
# TAB 1: CHURN OVERVIEW
# ==========================================

if has_churn_target:

    with tab1:

        st.subheader("Churn Distribution")

        col1, col2 = st.columns(2)

        with col1:

            status_data = (
                valid_df["_churn_status"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Records")
            )

            fig = px.pie(
                status_data,
                names="Status",
                values="Records",
                hole=0.55,
                color="Status",
                color_discrete_map=CHURN_COLORS,
                title="Churned vs Retained"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            if (
                category_column
                and category_column in valid_df.columns
            ):

                category_data = make_category_analysis(
                    valid_df,
                    category_column
                )

                fig = px.bar(
                    category_data,
                    x=category_column,
                    y="Churn_Rate",
                    text_auto=".1f",
                    title=f"Churn Rate by {category_column}"
                )

                fig.update_layout(
                    yaxis_title="Churn Rate (%)",
                    xaxis_title=category_column
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                show_empty_chart_message(
                    "Map a category column in the dataset settings "
                    "to view category-wise churn."
                )

        st.divider()
        st.subheader("Duration Analysis")

        if is_numeric_column(valid_df, duration_column):

            fig = px.box(
                valid_df,
                x="_churn_status",
                y=duration_column,
                color="_churn_status",
                color_discrete_map=CHURN_COLORS,
                title=f"{duration_column} by Churn Status"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            show_empty_chart_message(
                "No numeric duration column is mapped. "
                "Select a suitable duration field to view this chart."
            )


# ==========================================
# TAB 2: CHURN DRIVERS
# ==========================================

if has_churn_target:

    with tab2:

        st.subheader("Explore Potential Churn Drivers")

        categorical_columns = [
            column
            for column in valid_df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
            if column not in {
                target_column,
                id_column,
                "_churn_flag",
                "_churn_status"
            }
            and valid_df[column].nunique(dropna=True) <= 30
        ]

        if categorical_columns:

            selected_driver = st.selectbox(
                "Select a category to analyse",
                categorical_columns,
                key=f"home_driver_{dataset_key}"
            )

            driver_data = make_category_analysis(
                valid_df,
                selected_driver
            )

            fig = px.bar(
                driver_data,
                x=selected_driver,
                y="Churn_Rate",
                color="Churn_Rate",
                text_auto=".1f",
                title=f"Churn Rate by {selected_driver}"
            )

            fig.update_layout(
                xaxis_title=selected_driver,
                yaxis_title="Churn Rate (%)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Driver Analysis Details")

            st.dataframe(
                driver_data,
                use_container_width=True,
                hide_index=True
            )

        else:

            show_empty_chart_message(
                "No suitable categorical columns are available "
                "for churn-driver analysis."
            )

        if is_numeric_column(valid_df, financial_column):

            st.divider()
            st.subheader("Financial Field Distribution")

            fig = px.histogram(
                valid_df,
                x=financial_column,
                color="_churn_status",
                barmode="overlay",
                opacity=0.7,
                color_discrete_map=CHURN_COLORS,
                title=f"{financial_column} by Churn Status"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ==========================================
# TAB 3: SEGMENTATION & RISK
# ==========================================

if has_churn_target:

    with tab3:

        st.subheader("Segment-wise Churn Analysis")

        if (
            category_column
            and category_column in valid_df.columns
        ):

            segment_data = make_category_analysis(
                valid_df,
                category_column
            )

            col1, col2 = st.columns(2)

            with col1:

                fig = px.bar(
                    segment_data,
                    x=category_column,
                    y="Total_Records",
                    title=f"Records by {category_column}",
                    text_auto=True
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                fig = px.bar(
                    segment_data,
                    x=category_column,
                    y="Churn_Rate",
                    title=f"Churn Rate by {category_column}",
                    text_auto=".1f"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Segment Details")

            st.dataframe(
                segment_data,
                use_container_width=True,
                hide_index=True
            )

            if not segment_data.empty:

                highest_risk = segment_data.iloc[0]

                st.info(
                    f"**Highest observed churn segment:** "
                    f"{highest_risk[category_column]} "
                    f"with a churn rate of "
                    f"{highest_risk['Churn_Rate']:.2f}%."
                )

        else:

            show_empty_chart_message(
                "Map a category column to enable segment-wise "
                "churn analysis."
            )

        st.divider()
        st.subheader("Numeric Field Comparison")

        numeric_columns = [
            column
            for column in valid_df.select_dtypes(
                include="number"
            ).columns
            if column not in {
                target_column,
                id_column,
                "_churn_flag"
            }
        ]

        if numeric_columns:

            selected_numeric = st.selectbox(
                "Choose a numeric field",
                numeric_columns,
                key=f"home_segment_numeric_{dataset_key}"
            )

            fig = px.box(
                valid_df,
                x="_churn_status",
                y=selected_numeric,
                color="_churn_status",
                color_discrete_map=CHURN_COLORS,
                title=f"{selected_numeric} by Churn Status"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            show_empty_chart_message(
                "No suitable numeric fields are available."
            )


# ==========================================
# TAB 4: DATASET
# ==========================================

with tab4:

    st.subheader("Active Dataset")

    st.caption(
        "Explore records from the currently selected dataset."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Download Data")

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Filtered Dataset",
        data=csv_data,
        file_name=f"churnwatch_{dataset_key[:12]}.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# BUSINESS INSIGHTS
# ==========================================

if has_churn_target:

    st.divider()
    st.header("💡 Business Insights")

    if (
        category_column
        and category_column in valid_df.columns
    ):

        category_rates = make_category_analysis(
            valid_df,
            category_column
        )

        if not category_rates.empty:

            highest = category_rates.iloc[0]

            st.info(
                f"**Category Insight:** "
                f"{highest[category_column]} has the highest "
                f"observed churn rate at "
                f"{highest['Churn_Rate']:.2f}%."
            )

    if is_numeric_column(valid_df, duration_column):

        churned_duration = pd.to_numeric(
            churned_df[duration_column],
            errors="coerce"
        ).mean()

        retained_duration = pd.to_numeric(
            retained_df[duration_column],
            errors="coerce"
        ).mean()

        if (
            pd.notna(churned_duration)
            and pd.notna(retained_duration)
        ):

            st.info(
                f"**Duration Insight:** Average "
                f"{duration_column} is {churned_duration:.2f} "
                f"for churned records and {retained_duration:.2f} "
                f"for retained records."
            )

    if is_numeric_column(valid_df, financial_column):

        exposure = pd.to_numeric(
            churned_df[financial_column],
            errors="coerce"
        ).sum()

        st.info(
            f"**Financial Insight:** Churned records account for "
            f"{exposure:,.2f} in the mapped field "
            f"({financial_column}). This is an observed value, "
            f"not confirmed future revenue loss."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Churn Intelligence Platform"
)

st.caption(
    "Built with Python | Streamlit | Pandas | Plotly | MySQL"
)
