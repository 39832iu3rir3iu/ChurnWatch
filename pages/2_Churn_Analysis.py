
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Churn Analysis | ChurnWatch",
    page_icon="📉",
    layout="wide"
)

COLORS = {
    "Churned": "#EF4444",
    "Retained": "#10B981"
}

TEMPLATE = "plotly_white"


def style_chart(fig, height=400):
    fig.update_layout(
        template=TEMPLATE,
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        font=dict(family="Arial", size=12, color="#334155"),
        title_font=dict(size=17, color="#1E293B"),
        legend_title_text=""
    )
    return fig


def numeric_column(df, column):
    return (
        column is not None
        and column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    )


def category_summary(df, column):
    result = (
        df.groupby(column, dropna=False)
        .agg(
            Total_Records=("_churn_flag", "count"),
            Churned_Records=("_churn_flag", "sum")
        )
        .reset_index()
    )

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

st.title("📉 Customer Churn Analysis")

try:
    df, config = get_active_dataset()

except Exception as error:
    st.error(f"Unable to load active dataset: {error}")
    st.stop()

if df is None or df.empty:
    st.warning("Please select a dataset from the Home page first.")
    st.stop()

if config is None:
    st.error("Dataset configuration is unavailable. Please reselect your dataset.")
    st.stop()

df = df.copy()

dataset_name = config.get("dataset_name", "Active Dataset")
dataset_key = config.get("dataset_key", "default")

target_column = config.get("target_column")
category_column = config.get("category_column")
duration_column = config.get("duration_column")
financial_column = config.get("financial_column")
id_column = config.get("id_column")

has_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

st.caption(f"Active Dataset: {dataset_name}")
st.caption(f"Total Dataset Records: {len(df):,}")

# Churn-specific analysis requires a valid mapped target.
if not has_target:
    st.info(
        "This dataset does not have a confirmed churn/attrition target. "
        "Churn-specific analysis is unavailable. "
        "Please configure the target column and positive label "
        "in the Dataset Manager."
    )

    st.subheader("Dataset Preview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", f"{len(df.columns):,}")
    c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.stop()


# Only records with valid target labels are used.
df = df[df["_churn_flag"].notna()].copy()

if df.empty:
    st.warning("No valid churn-labelled records are available.")
    st.stop()

df["_churn_status"] = df["_churn_flag"].map({
    1: "Churned",
    0: "Retained"
})

df = df[df["_churn_status"].notna()].copy()

st.caption(f"Records available for churn analysis: {len(df):,}")

st.divider()


# ==========================================
# DYNAMIC FILTERS
# ==========================================

st.sidebar.title("📉 Churn Analysis")
st.sidebar.caption("UNIVERSAL CHURN INTELLIGENCE")
st.sidebar.divider()
st.sidebar.subheader("Analysis Filters")

filtered_df = df.copy()

filter_columns = []

if category_column and category_column in df.columns:
    filter_columns.append(category_column)

for column in df.select_dtypes(
    include=["object", "category", "bool"]
).columns:

    if column in filter_columns or column in {
        target_column,
        id_column,
        "_churn_flag",
        "_churn_status"
    }:
        continue

    if df[column].nunique(dropna=True) <= 30:
        filter_columns.append(column)

filter_columns = filter_columns[:4]

for column in filter_columns:

    options = sorted(
        df[column].dropna().unique().tolist(),
        key=str
    )

    filter_key = f"churn_filter_{dataset_key}_{column}"

    selected = st.sidebar.multiselect(
        column,
        options=options,
        default=options,
        key=filter_key
    )

    filtered_df = filtered_df[
        filtered_df[column].isin(selected)
    ]

if st.sidebar.button("Reset Filters", use_container_width=True):

    for column in filter_columns:
        filter_key = f"churn_filter_{dataset_key}_{column}"
        st.session_state.pop(filter_key, None)

    st.rerun()

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# ==========================================
# KPI CALCULATIONS
# ==========================================

churned = filtered_df[filtered_df["_churn_flag"] == 1]
retained = filtered_df[filtered_df["_churn_flag"] == 0]

total = len(filtered_df)
churn_count = len(churned)
retained_count = len(retained)

churn_rate = (churn_count / total) * 100
retention_rate = (retained_count / total) * 100

st.subheader("Churn Performance Overview")

kpis = st.columns(4)

kpis[0].metric("Total Records", f"{total:,}")
kpis[1].metric("Churned Records", f"{churn_count:,}")
kpis[2].metric("Churn Rate", f"{churn_rate:.2f}%")
kpis[3].metric("Retention Rate", f"{retention_rate:.2f}%")

st.divider()


# ==========================================
# ANALYSIS TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Churn Overview",
    "⏳ Duration Analysis",
    "🔍 Category Analysis",
    "📋 Dataset Records"
])


# ==========================================
# TAB 1: CHURN OVERVIEW
# ==========================================

with tab1:

    st.subheader("Churn Distribution")

    status_data = (
        filtered_df["_churn_status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Records")
    )

    fig = px.pie(
        status_data,
        names="Status",
        values="Records",
        hole=0.5,
        color="Status",
        color_discrete_map=COLORS,
        title="Churned vs Retained"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    if numeric_column(filtered_df, financial_column):

        st.subheader(f"{financial_column} Distribution")

        fig = px.histogram(
            filtered_df,
            x=financial_column,
            color="_churn_status",
            barmode="overlay",
            color_discrete_map=COLORS
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    else:
        st.info("No mapped numeric financial field is available.")


# ==========================================
# TAB 2: DURATION ANALYSIS
# ==========================================

with tab2:

    st.subheader("Duration and Churn")

    if numeric_column(filtered_df, duration_column):

        duration_data = filtered_df.copy()

        duration_data[duration_column] = pd.to_numeric(
            duration_data[duration_column],
            errors="coerce"
        )

        duration_data = duration_data.dropna(
            subset=[duration_column]
        )

        if not duration_data.empty:

            fig = px.box(
                duration_data,
                x="_churn_status",
                y=duration_column,
                color="_churn_status",
                color_discrete_map=COLORS,
                title=f"{duration_column} by Churn Status"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            averages = duration_data.groupby(
                "_churn_status"
            )[duration_column].mean()

            c1, c2 = st.columns(2)

            c1.metric(
                "Average Churned Duration",
                f"{averages.get('Churned', float('nan')):.2f}"
            )

            c2.metric(
                "Average Retained Duration",
                f"{averages.get('Retained', float('nan')):.2f}"
            )

        else:
            st.info("No valid numeric duration values are available.")

    else:
        st.info(
            "No numeric duration field is mapped. "
            "Select one in Dataset Manager."
        )


# ==========================================
# TAB 3: CATEGORY ANALYSIS
# ==========================================

with tab3:

    st.subheader("Category-wise Churn Analysis")

    categorical_columns = [
        column
        for column in filtered_df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
        if column not in {
            target_column,
            id_column,
            "_churn_flag",
            "_churn_status"
        }
        and filtered_df[column].nunique(dropna=True) <= 50
    ]

    if categorical_columns:

        default_index = (
            categorical_columns.index(category_column)
            if category_column in categorical_columns
            else 0
        )

        selected_category = st.selectbox(
            "Select category",
            categorical_columns,
            index=default_index,
            key=f"churn_category_{dataset_key}"
        )

        result = category_summary(
            filtered_df,
            selected_category
        )

        fig = px.bar(
            result,
            x=selected_category,
            y="Churn_Rate",
            color="Churn_Rate",
            text_auto=".1f",
            title=f"Churn Rate by {selected_category}"
        )

        fig.update_layout(yaxis_title="Churn Rate (%)")

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            result,
            use_container_width=True,
            hide_index=True
        )

        if not result.empty:

            highest = result.iloc[0]

            st.info(
                f"Highest observed churn category: "
                f"{highest[selected_category]} "
                f"({highest['Churn_Rate']:.2f}%)."
            )

    else:
        st.info("No suitable categorical fields are available.")


# ==========================================
# TAB 4: DATASET RECORDS
# ==========================================

with tab4:

    st.subheader("Filtered Dataset")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Filtered Dataset",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="churnwatch_analysis.csv",
        mime="text/csv",
        key=f"churn_download_{dataset_key}"
    )


# ==========================================
# BUSINESS INSIGHTS
# ==========================================

st.divider()
st.header("💡 Business Insights")

if category_column and category_column in filtered_df.columns:

    result = category_summary(filtered_df, category_column)

    if not result.empty:

        highest = result.iloc[0]

        st.info(
            f"{category_column} insight: "
            f"{highest[category_column]} has the highest "
            f"observed churn rate at "
            f"{highest['Churn_Rate']:.2f}%."
        )

if numeric_column(filtered_df, duration_column):

    churn_duration = pd.to_numeric(
        churned[duration_column],
        errors="coerce"
    ).mean()

    retained_duration = pd.to_numeric(
        retained[duration_column],
        errors="coerce"
    ).mean()

    if pd.notna(churn_duration) and pd.notna(retained_duration):

        st.info(
            f"Average {duration_column}: "
            f"{churn_duration:.2f} for churned records and "
            f"{retained_duration:.2f} for retained records."
        )

if numeric_column(filtered_df, financial_column):

    exposure = pd.to_numeric(
        churned[financial_column],
        errors="coerce"
    ).sum()

    st.info(
        f"Observed {financial_column} associated with churned "
        f"records: {exposure:,.2f}. This is not a future "
        f"revenue-loss forecast."
    )

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Churn Intelligence Platform"
)
