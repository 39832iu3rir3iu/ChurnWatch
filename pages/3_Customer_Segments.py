
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segments | ChurnWatch",
    page_icon="👥",
    layout="wide"
)

COLORS = {
    "Primary": "#3B82F6",
    "Secondary": "#8B5CF6",
    "Warning": "#F59E0B",
    "Churned": "#EF4444",
    "Retained": "#10B981"
}


def style_chart(fig, height=400):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        font=dict(family="Arial", size=12, color="#334155"),
        title_font=dict(size=17, color="#1E293B"),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_size=12)
    )
    return fig


def numeric_column(df, column):
    return (
        column is not None
        and column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    )


def record_count(df, id_column):
    if id_column and id_column in df.columns:
        return df[id_column].nunique(dropna=True)
    return len(df)


def make_segments(df, duration_column, financial_column):
    result = df.copy()

    result["_duration_numeric"] = pd.to_numeric(
        result[duration_column], errors="coerce"
    )

    result["_financial_numeric"] = pd.to_numeric(
        result[financial_column], errors="coerce"
    )

    result = result.dropna(
        subset=["_duration_numeric", "_financial_numeric"]
    ).copy()

    if result.empty:
        return result

    result["Duration Segment"] = pd.cut(
        result["_duration_numeric"],
        bins=[float("-inf"), 12, 24, 48, float("inf")],
        labels=[
            "Short Duration",
            "Developing",
            "Established",
            "Long Duration"
        ]
    )

    percentile = result["_financial_numeric"].rank(
        method="average",
        pct=True
    )

    result["Value Segment"] = pd.cut(
        percentile,
        bins=[0, 1/3, 2/3, 1],
        labels=["Low Value", "Medium Value", "High Value"],
        include_lowest=True
    )

    result["Customer Segment"] = (
        result["Duration Segment"].astype(str)
        + " | "
        + result["Value Segment"].astype(str)
    )

    return result


# ==========================================
# LOAD ACTIVE DATASET
# ==========================================

st.title("👥 Customer Segmentation")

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

id_column = config.get("id_column")
duration_column = config.get("duration_column")
financial_column = config.get("financial_column")
category_column = config.get("category_column")
target_column = config.get("target_column")

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

# Use mapped numeric fields. If mappings are missing,
# select available numeric fields as a fallback.

numeric_columns = [
    col for col in df.select_dtypes(include="number").columns
    if col not in {"_churn_flag"}
]

if not numeric_column(df, duration_column):
    duration_column = next(
        (col for col in numeric_columns if col != id_column),
        None
    )

if not numeric_column(df, financial_column):
    financial_column = next(
        (
            col for col in numeric_columns
            if col != id_column and col != duration_column
        ),
        None
    )

st.caption(f"Active Dataset: {dataset_name}")
st.caption(f"Total Records: {len(df):,}")

if not numeric_column(df, duration_column):
    st.warning(
        "No suitable numeric duration or first segmentation field "
        "is available. Configure a numeric duration field in Dataset Manager."
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.stop()

if not numeric_column(df, financial_column):
    st.warning(
        "No suitable second numeric field is available for value segmentation. "
        "Configure a numeric financial/value field in Dataset Manager."
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.stop()

# Create numeric working columns without changing original data.
df["_segment_duration"] = pd.to_numeric(
    df[duration_column], errors="coerce"
)
df["_segment_value"] = pd.to_numeric(
    df[financial_column], errors="coerce"
)

df = df.dropna(
    subset=["_segment_duration", "_segment_value"]
).copy()

if df.empty:
    st.warning("No valid records are available for segmentation.")
    st.stop()

st.caption(
    f"Segmentation fields: {duration_column} and {financial_column}"
)

st.divider()


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.title("👥 Customer Segments")
st.sidebar.caption("UNIVERSAL CUSTOMER SEGMENTATION")
st.sidebar.divider()
st.sidebar.subheader("Segmentation Filters")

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
        "_segment_duration",
        "_segment_value"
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

    key = f"segment_filter_{dataset_key}_{column}"

    selected = st.sidebar.multiselect(
        column,
        options=options,
        default=options,
        key=key
    )

    filtered_df = filtered_df[
        filtered_df[column].isin(selected)
    ]

# Churn filter is only shown when a valid target exists.
if has_churn_target:

    filtered_df["_segment_status"] = filtered_df[
        "_churn_flag"
    ].map({
        1: "Churned",
        0: "Retained"
    })

    status_options = ["Churned", "Retained"]

    selected_status = st.sidebar.multiselect(
        "Customer Status",
        options=status_options,
        default=status_options,
        key=f"segment_status_{dataset_key}"
    )

    filtered_df = filtered_df[
        filtered_df["_segment_status"].isin(selected_status)
    ]

if st.sidebar.button("Reset Filters", use_container_width=True):

    for column in filter_columns:
        st.session_state.pop(
            f"segment_filter_{dataset_key}_{column}",
            None
        )

    if has_churn_target:
        st.session_state.pop(
            f"segment_status_{dataset_key}",
            None
        )

    st.rerun()


# ==========================================
# APPLY SEGMENTATION
# ==========================================

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

filtered_df = make_segments(
    filtered_df,
    "_segment_duration",
    "_segment_value"
)

if filtered_df.empty:
    st.warning("Unable to create segments from the available records.")
    st.stop()


# ==========================================
# KPI CALCULATIONS
# ==========================================

total_records = len(filtered_df)

high_value = filtered_df[
    filtered_df["Value Segment"] == "High Value"
]

long_duration = filtered_df[
    filtered_df["Duration Segment"] == "Long Duration"
]

average_value = filtered_df["_segment_value"].mean()

if has_churn_target:
    churned = filtered_df[
        filtered_df["_churn_flag"] == 1
    ]
    churn_rate = len(churned) / total_records * 100


# ==========================================
# HEADER AND KPIs
# ==========================================

st.markdown(
    """
    Identify meaningful customer groups using available
    duration and value-related data.

    Explore customer distribution, spending behaviour,
    loyalty patterns and retention performance where available.
    """
)

st.divider()

st.subheader("Segmentation Performance")

if has_churn_target:
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("High Value Records", f"{len(high_value):,}")
    c3.metric("Long Duration Records", f"{len(long_duration):,}")
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

else:
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("High Value Records", f"{len(high_value):,}")
    c3.metric("Long Duration Records", f"{len(long_duration):,}")
    c4.metric("Average Value", f"{average_value:,.2f}")

st.divider()


# ==========================================
# ANALYTICS TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Duration Analysis",
    "💰 Value Analysis",
    "🎯 Segment Churn",
    "⭐ High Value Records",
    "📋 Segment Records"
])


# ==========================================
# TAB 1: DURATION ANALYSIS
# ==========================================

with tab1:

    st.subheader(f"Records by {duration_column}")

    duration_data = (
        filtered_df["Duration Segment"]
        .value_counts(sort=False)
        .rename_axis("Duration Segment")
        .reset_index(name="Records")
    )

    fig1 = px.bar(
        duration_data,
        x="Duration Segment",
        y="Records",
        color="Duration Segment",
        text_auto=True,
        title="Distribution Across Duration Groups"
    )

    st.plotly_chart(
        style_chart(fig1),
        use_container_width=True
    )

    st.subheader("Duration Segment Summary")

    duration_summary = filtered_df.groupby(
        "Duration Segment",
        observed=False
    ).agg(
        Total_Records=("_segment_duration", "count"),
        Average_Value=("_segment_value", "mean")
    ).reset_index()

    if has_churn_target:
        churn_summary = filtered_df.groupby(
            "Duration Segment",
            observed=False
        ).agg(
            Churned_Records=("_churn_flag", "sum")
        ).reset_index()

        duration_summary = duration_summary.merge(
            churn_summary,
            on="Duration Segment",
            how="left"
        )

        duration_summary["Churn_Rate"] = (
            duration_summary["Churned_Records"]
            / duration_summary["Total_Records"].replace(0, float("nan"))
        ) * 100

    st.dataframe(
        duration_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 2: VALUE ANALYSIS
# ==========================================

with tab2:

    st.subheader(f"Distribution by {financial_column}")

    value_data = (
        filtered_df["Value Segment"]
        .value_counts(sort=False)
        .rename_axis("Value Segment")
        .reset_index(name="Records")
    )

    fig2 = px.pie(
        value_data,
        names="Value Segment",
        values="Records",
        hole=0.55,
        title="Record Distribution by Relative Value",
        color="Value Segment",
        color_discrete_map={
            "Low Value": "#10B981",
            "Medium Value": "#3B82F6",
            "High Value": "#F59E0B"
        }
    )

    st.plotly_chart(
        style_chart(fig2),
        use_container_width=True
    )

    value_summary = filtered_df.groupby(
        "Value Segment",
        observed=False
    ).agg(
        Total_Records=("_segment_value", "count"),
        Average_Value=("_segment_value", "mean"),
        Average_Duration=("_segment_duration", "mean")
    ).reset_index()

    st.subheader("Value Segment Details")

    st.dataframe(
        value_summary,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Value groups are relative to the currently filtered dataset, "
        "not fixed industry benchmarks."
    )


# ==========================================
# TAB 3: SEGMENT-WISE CHURN
# ==========================================

with tab3:

    st.subheader("Churn Across Customer Segments")

    if has_churn_target:

        segment_analysis = filtered_df.groupby(
            "Customer Segment",
            observed=False
        ).agg(
            Total_Records=("_churn_flag", "count"),
            Churned_Records=("_churn_flag", "sum"),
            Average_Value=("_segment_value", "mean")
        ).reset_index()

        segment_analysis["Churn_Rate"] = (
            segment_analysis["Churned_Records"]
            / segment_analysis["Total_Records"].replace(0, float("nan"))
        ) * 100

        segment_analysis = segment_analysis.dropna(
            subset=["Churn_Rate"]
        )

        if not segment_analysis.empty:

            segment_analysis = segment_analysis.sort_values(
                "Churn_Rate",
                ascending=False
            )

            fig3 = px.bar(
                segment_analysis,
                x="Customer Segment",
                y="Churn_Rate",
                color="Churn_Rate",
                text_auto=".1f",
                color_continuous_scale="Reds",
                title="Churn Rate by Combined Segment"
            )

            fig3.update_layout(
                xaxis_title="Customer Segment",
                yaxis_title="Churn Rate (%)"
            )

            st.plotly_chart(
                style_chart(fig3, height=480),
                use_container_width=True
            )

            st.dataframe(
                segment_analysis,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No segment churn data is available.")

    else:
        st.info(
            "Churn analysis is unavailable because this dataset "
            "does not have a confirmed churn target. "
            "Other segmentation analytics remain available."
        )


# ==========================================
# TAB 4: HIGH VALUE RECORDS
# ==========================================

with tab4:

    st.subheader("High Value Record Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "High Value Records",
        f"{len(high_value):,}"
    )

    c2.metric(
        f"Average {financial_column}",
        f"{high_value['_segment_value'].mean():,.2f}"
        if not high_value.empty else "N/A"
    )

    if has_churn_target:
        high_value_churn = (
            high_value["_churn_flag"].mean() * 100
            if not high_value.empty else None
        )

        c3.metric(
            "High Value Churn Rate",
            f"{high_value_churn:.2f}%"
            if high_value_churn is not None else "N/A"
        )
    else:
        c3.metric(
            f"Average {duration_column}",
            f"{high_value['_segment_duration'].mean():,.2f}"
            if not high_value.empty else "N/A"
        )

    st.caption(
        "High value records are identified using relative value rank "
        "within the currently filtered dataset."
    )

    st.divider()

    st.subheader("High Value Records")

    display_columns = [
        col for col in [
            id_column,
            duration_column,
            financial_column,
            category_column,
            target_column,
            "Duration Segment",
            "Value Segment",
            "Customer Segment"
        ]
        if col and col in high_value.columns
    ]

    display_columns = list(dict.fromkeys(display_columns))

    if high_value.empty:
        st.info("No records are available in the high value segment.")
    else:
        st.dataframe(
            high_value[display_columns].sort_values(
                "_segment_value",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# TAB 5: CUSTOMER RECORDS
# ==========================================

with tab5:

    st.subheader("Complete Segment Records")

    st.caption(
        f"Displaying {total_records:,} filtered records."
    )

    st.dataframe(
        filtered_df.drop(
            columns=["_segment_duration", "_segment_value"],
            errors="ignore"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Segment Data",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="churnwatch_customer_segments.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"segment_download_{dataset_key}"
    )


# ==========================================
# BUSINESS OBSERVATIONS
# ==========================================

st.divider()

st.header("💡 Customer Segment Insights")

col1, col2 = st.columns(2)

with col1:

    st.info(
        f"**Current Dataset:** {dataset_name} "
        f"contains {total_records:,} records in this analysis."
    )

    st.info(
        f"**High Value Group:** {len(high_value):,} "
        f"records belong to the high value segment."
    )

with col2:

    st.info(
        f"**Long Duration Group:** {len(long_duration):,} "
        f"records belong to the long duration segment."
    )

    st.info(
        f"**Average {financial_column}:** "
        f"{average_value:,.2f} across the filtered records."
    )

if has_churn_target:
    st.info(
        f"**Observed Churn Rate:** {churn_rate:.2f}% "
        "within the currently filtered records."
    )

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Churn Intelligence Platform"
)

st.caption(
    "Powered by Python, Streamlit, Pandas and Plotly"
)
