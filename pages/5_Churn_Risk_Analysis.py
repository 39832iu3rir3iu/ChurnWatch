
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Churn Risk Analysis | ChurnWatch",
    page_icon="🎯",
    layout="wide"
)

COLORS = {
    "High Risk": "#F87171",
    "Medium Risk": "#FBBF24",
    "Low Risk": "#34D399"
}


def style_chart(fig, height=420):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        title_font_size=17,
        legend_title_text=""
    )
    return fig


def classify_risk(churn_rate):
    if pd.isna(churn_rate):
        return "Unavailable"
    if churn_rate >= 50:
        return "High Risk"
    elif churn_rate >= 25:
        return "Medium Risk"
    return "Low Risk"


def get_segment_summary(df, group_columns, value_column=None):

    aggregations = {
        "Total_Records": ("_churn_flag", "count"),
        "Churned_Records": ("_churn_flag", "sum")
    }

    if value_column and value_column in df.columns:
        aggregations["Value_Associated_With_Churn"] = (
            value_column,
            lambda x: pd.to_numeric(
                x[df.loc[x.index, "_churn_flag"] == 1],
                errors="coerce"
            ).sum()
        )

    if group_columns:
        result = (
            df.groupby(
                group_columns,
                dropna=False,
                observed=True
            )
            .agg(**aggregations)
            .reset_index()
        )
    else:
        result = pd.DataFrame([
            {
                "Total_Records": int(df["_churn_flag"].count()),
                "Churned_Records": int(df["_churn_flag"].sum()),
                **(
                    {
                        "Value_Associated_With_Churn": pd.to_numeric(
                            df.loc[
                                df["_churn_flag"] == 1,
                                value_column
                            ],
                            errors="coerce"
                        ).sum()
                    }
                    if value_column and value_column in df.columns
                    else {}
                )
            }
        ])

    result["Churn_Rate"] = (
        result["Churned_Records"]
        / result["Total_Records"].replace(0, float("nan"))
    ) * 100

    result["Risk_Category"] = result["Churn_Rate"].apply(
        classify_risk
    )

    return result.sort_values(
        "Churn_Rate",
        ascending=False
    )


# ==========================================
# LOAD ACTIVE DATASET
# ==========================================

st.title("🎯 Churn Risk Analysis")

st.markdown(
    "Identify customer segments with higher observed churn rates "
    "to support targeted retention strategies."
)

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
id_column = config.get("id_column")
category_column = config.get("category_column")
financial_column = config.get("financial_column")

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

st.caption(f"Active Dataset: {dataset_name}")
st.caption(f"Total Dataset Records: {len(df):,}")

if not has_churn_target:

    st.info(
        "Churn Risk Analysis is unavailable because this dataset "
        "does not have a confirmed churn/attrition target. "
        "Configure the target column and positive label in Dataset Manager."
    )

    st.subheader("Dataset Overview")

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


# Only valid target-labelled records are analysed.
df = df[df["_churn_flag"].notna()].copy()

if df.empty:
    st.warning("No valid churn-labelled records are available.")
    st.stop()

df["_churn_flag"] = pd.to_numeric(
    df["_churn_flag"],
    errors="coerce"
)

df = df[
    df["_churn_flag"].isin([0, 1])
].copy()

if df.empty:
    st.warning("No valid binary churn records are available.")
    st.stop()

st.caption(
    f"Records available for risk analysis: {len(df):,}"
)

st.divider()


# ==========================================
# DYNAMIC CATEGORY AND VALUE FIELDS
# ==========================================

categorical_columns = [
    column
    for column in df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns
    if column not in {
        target_column,
        id_column,
        "_churn_flag",
        "_churn_status"
    }
    and 1 < df[column].nunique(dropna=True) <= 50
]

if category_column in categorical_columns:
    categorical_columns.remove(category_column)
    categorical_columns.insert(0, category_column)

numeric_columns = [
    column
    for column in df.select_dtypes(include="number").columns
    if column not in {"_churn_flag"}
    and column != id_column
]

if financial_column not in numeric_columns:
    financial_column = None

# Keep a mapped financial field when available.
if financial_column is None and numeric_columns:
    financial_column = numeric_columns[0]


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.title("🎯 Churn Risk Analysis")
st.sidebar.caption("UNIVERSAL RISK INTELLIGENCE")
st.sidebar.divider()

st.sidebar.subheader("Analysis Filters")

filtered_df = df.copy()

filter_columns = categorical_columns[:4]

for column in filter_columns:

    options = sorted(
        df[column].dropna().unique().tolist(),
        key=str
    )

    key = f"risk_filter_{dataset_key}_{column}"

    selected = st.sidebar.multiselect(
        column,
        options=options,
        default=options,
        key=key
    )

    filtered_df = filtered_df[
        filtered_df[column].isin(selected)
    ]

if st.sidebar.button("Reset Filters", use_container_width=True):

    for column in filter_columns:
        st.session_state.pop(
            f"risk_filter_{dataset_key}_{column}",
            None
        )

    st.rerun()

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# ==========================================
# SEGMENT GROUPING
# ==========================================

if categorical_columns:

    default_group_columns = categorical_columns[:2]

    selected_group_columns = st.multiselect(
        "Select fields for risk segmentation",
        options=categorical_columns,
        default=default_group_columns,
        key=f"risk_group_columns_{dataset_key}"
    )

else:
    selected_group_columns = []

if not selected_group_columns:
    st.info(
        "No categorical segmentation fields selected. "
        "The analysis will show overall churn risk."
    )

risk_analysis = get_segment_summary(
    filtered_df,
    selected_group_columns,
    financial_column
)

if risk_analysis.empty:
    st.warning("No customer segments are available for analysis.")
    st.stop()

st.divider()


# ==========================================
# CUSTOMER RISK CLASSIFICATION
# ==========================================

st.header("🚦 Customer Risk Classification")

st.markdown(
    "Segments are classified using their observed historical "
    "churn rates. These categories are analytical indicators, "
    "not individual machine-learning predictions."
)

risk_counts = (
    risk_analysis["Risk_Category"]
    .value_counts()
    .reindex(
        ["High Risk", "Medium Risk", "Low Risk"],
        fill_value=0
    )
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "🔴 High Risk Segments",
    int(risk_counts["High Risk"])
)

col2.metric(
    "🟠 Medium Risk Segments",
    int(risk_counts["Medium Risk"])
)

col3.metric(
    "🟢 Low Risk Segments",
    int(risk_counts["Low Risk"])
)

risk_chart_data = risk_counts.reset_index()
risk_chart_data.columns = [
    "Risk Category",
    "Number of Segments"
]

fig_classification = px.bar(
    risk_chart_data,
    x="Risk Category",
    y="Number of Segments",
    color="Risk Category",
    text="Number of Segments",
    title="Segments by Risk Category",
    color_discrete_map=COLORS
)

st.plotly_chart(
    style_chart(fig_classification),
    use_container_width=True
)

st.subheader("Risk Classification Details")

st.dataframe(
    risk_analysis,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Risk thresholds: High ≥ 50%, Medium ≥ 25% and < 50%, "
    "Low < 25%. These are configurable analytical thresholds "
    "in concept, not machine-learning predictions."
)


# ==========================================
# RETENTION OPPORTUNITY ANALYSIS
# ==========================================

st.divider()

st.header("💰 Retention Opportunity Analysis")

st.markdown(
    "Identify segments with the highest observed value "
    "associated with churned records."
)

if financial_column and "Value_Associated_With_Churn" in risk_analysis.columns:

    retention_analysis = risk_analysis.sort_values(
        "Value_Associated_With_Churn",
        ascending=False
    )

    highest_exposure = retention_analysis.iloc[0]

    col1, col2 = st.columns(2)

    col1.metric(
        f"Highest {financial_column} Associated with Churn",
        f"{highest_exposure['Value_Associated_With_Churn']:,.2f}"
    )

    col2.metric(
        "Highest Churn Segment Volume",
        f"{int(risk_analysis['Churned_Records'].max()):,}"
    )

    chart_columns = selected_group_columns[:2]

    if chart_columns:

        exposure_chart = retention_analysis.copy()

        exposure_chart["Segment"] = exposure_chart[
            chart_columns
        ].astype(str).agg(" | ".join, axis=1)

        fig_exposure = px.bar(
            exposure_chart.head(20),
            x="Segment",
            y="Value_Associated_With_Churn",
            color="Risk_Category",
            text_auto=".2s",
            color_discrete_map=COLORS,
            title=f"{financial_column} Associated with Churn by Segment"
        )

        st.plotly_chart(
            style_chart(fig_exposure, 450),
            use_container_width=True
        )

    st.subheader("Retention Opportunity Details")

    st.dataframe(
        retention_analysis,
        use_container_width=True,
        hide_index=True
    )

    highest_segment_name = " | ".join(
        str(highest_exposure[column])
        for column in selected_group_columns
    ) if selected_group_columns else "Overall Dataset"

    st.info(
        f"Segment {highest_segment_name} has the highest observed "
        f"{financial_column} associated with churned records: "
        f"{highest_exposure['Value_Associated_With_Churn']:,.2f}. "
        "Investigate this segment's customer experience and retention needs."
    )

    st.caption(
        "This represents historical values associated with churned "
        "records. It is not a confirmed future revenue-loss forecast."
    )

else:

    st.info(
        "No mapped numeric financial/value field is available. "
        "Churn volume and churn rate analysis are still available."
    )


# ==========================================
# HIGHEST RISK SEGMENT
# ==========================================

st.divider()

st.header("⚠️ Highest Risk Segment")

highest_risk = risk_analysis.iloc[0]

highest_segment_name = (
    " | ".join(
        str(highest_risk[column])
        for column in selected_group_columns
    )
    if selected_group_columns
    else "Overall Dataset"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Highest Risk Segment",
    highest_segment_name
)

col2.metric(
    "Observed Churn Rate",
    f"{highest_risk['Churn_Rate']:.2f}%"
)

col3.metric(
    "Churned Records",
    f"{int(highest_risk['Churned_Records']):,}"
)

if selected_group_columns:

    risk_chart_data = risk_analysis.copy()

    risk_chart_data["Segment"] = risk_chart_data[
        selected_group_columns
    ].astype(str).agg(" | ".join, axis=1)

    fig = px.bar(
        risk_chart_data.head(25),
        x="Segment",
        y="Churn_Rate",
        color="Risk_Category",
        text_auto=".1f",
        color_discrete_map=COLORS,
        title="Observed Churn Rate by Segment"
    )

    fig.update_layout(
        yaxis_title="Churn Rate (%)",
        xaxis_title="Customer Segment"
    )

    st.plotly_chart(
        style_chart(fig, 450),
        use_container_width=True
    )


# ==========================================
# CUSTOMER SEGMENT COMPARISON
# ==========================================

st.divider()

st.header("⚖️ Customer Segment Comparison")

st.markdown(
    "Compare two categories within a selected field "
    "to understand differences in observed churn behaviour."
)

if categorical_columns:

    comparison_column = st.selectbox(
        "Select comparison field",
        categorical_columns,
        key=f"risk_comparison_column_{dataset_key}"
    )

    comparison_options = sorted(
        filtered_df[comparison_column]
        .dropna()
        .unique()
        .tolist(),
        key=str
    )

    if len(comparison_options) >= 2:

        col1, col2 = st.columns(2)

        with col1:
            segment_a = st.selectbox(
                "Select First Segment",
                comparison_options,
                index=0,
                key=f"risk_comparison_a_{dataset_key}"
            )

        with col2:
            segment_b = st.selectbox(
                "Select Second Segment",
                comparison_options,
                index=1,
                key=f"risk_comparison_b_{dataset_key}"
            )

        if segment_a == segment_b:

            st.warning("Select two different segments.")

        else:

            comparison_df = filtered_df[
                filtered_df[comparison_column].isin(
                    [segment_a, segment_b]
                )
            ].copy()

            comparison = get_segment_summary(
                comparison_df,
                [comparison_column],
                financial_column
            )

            st.subheader("Comparison Results")

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            fig_comparison = px.bar(
                comparison,
                x=comparison_column,
                y="Churn_Rate",
                color="Risk_Category",
                text_auto=".2f",
                color_discrete_map=COLORS,
                title="Churn Rate Comparison"
            )

            fig_comparison.update_layout(
                yaxis_title="Churn Rate (%)"
            )

            st.plotly_chart(
                style_chart(fig_comparison),
                use_container_width=True
            )

    else:
        st.info(
            "At least two different categories are required "
            "for comparison."
        )

else:
    st.info(
        "No suitable categorical fields are available "
        "for segment comparison."
    )


# ==========================================
# DOWNLOADABLE ANALYSIS REPORT
# ==========================================

st.divider()

st.header("📥 Download Analysis Report")

st.markdown(
    "Export aggregated churn risk results for further analysis."
)

report_df = risk_analysis.copy()

report_df["Churn_Rate"] = report_df["Churn_Rate"].round(2)

if "Value_Associated_With_Churn" in report_df.columns:
    report_df["Value_Associated_With_Churn"] = (
        report_df["Value_Associated_With_Churn"].round(2)
    )

csv_data = report_df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    label="📊 Download Churn Risk Report",
    data=csv_data,
    file_name="ChurnWatch_Risk_Analysis.csv",
    mime="text/csv",
    use_container_width=True,
    key=f"risk_report_{dataset_key}"
)

st.caption(
    "Report contains aggregated segment data, not individual customer records."
)


# ==========================================
# EXECUTIVE SUMMARY
# ==========================================

st.divider()

st.header("📌 Executive Summary")

total_records = int(risk_analysis["Total_Records"].sum())
total_churned = int(risk_analysis["Churned_Records"].sum())

overall_churn_rate = (
    total_churned / total_records * 100
    if total_records > 0 else 0
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Overall Churn Rate",
    f"{overall_churn_rate:.2f}%"
)

col2.metric(
    "Total Churned Records",
    f"{total_churned:,}"
)

if financial_column and "Value_Associated_With_Churn" in risk_analysis.columns:

    total_value_attributed_to_churn = risk_analysis[
        "Value_Associated_With_Churn"
    ].sum()

    col3.metric(
        f"{financial_column} Associated with Churn",
        f"{total_value_attributed_to_churn:,.2f}"
    )

else:

    col3.metric(
        "Total Segments",
        f"{len(risk_analysis):,}"
    )

st.subheader("Key Business Findings")

st.markdown(
    f"""
    **1. Overall Churn**

    The observed churn rate is {overall_churn_rate:.2f}%
    across {total_records:,} labelled records.

    **2. Highest Risk Segment**

    {highest_segment_name} has an observed churn rate of
    {highest_risk['Churn_Rate']:.2f}%.

    **3. Churn Volume**

    {total_churned:,} records are labelled as churned
    in the currently selected dataset and filters.

    **4. Business Priority**

    Investigate high-churn segments, review customer feedback,
    and evaluate suitable retention improvements before
    making business decisions.
    """
)

st.caption(
    "Findings are based on observed historical data and do not "
    "establish causal relationships or predict individual churn."
)

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Churn Intelligence Platform"
)
