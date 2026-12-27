
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Business Insights | ChurnWatch",
    page_icon="💡",
    layout="wide"
)

CHART_TEMPLATE = "plotly_white"

COLORS = {
    "blue": "#2563EB",
    "red": "#DC2626",
    "green": "#16A34A",
    "orange": "#EA580C",
    "purple": "#7C3AED",
    "grey": "#64748B"
}


def style_chart(fig, height=400):
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        margin=dict(l=20, r=20, t=65, b=20),
        title_font_size=17,
        legend_title_text=""
    )
    return fig


def is_numeric(df, column):
    return (
        column is not None
        and column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    )


def make_summary(df, column, target_available):
    aggregations = {
        "Total_Records": (column, "size")
    }

    if target_available:
        aggregations["Churned_Records"] = ("_churn_flag", "sum")

    result = df.groupby(
        column,
        dropna=False
    ).agg(**aggregations).reset_index()

    if target_available:
        result["Churn_Rate"] = (
            result["Churned_Records"]
            / result["Total_Records"].replace(0, float("nan"))
        ) * 100

    return result


# =====================================
# LOAD ACTIVE DATASET
# =====================================

st.title("💡 Business Intelligence & Insights")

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
duration_column = config.get("duration_column")
financial_column = config.get("financial_column")

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

# Only labelled records are used for churn-specific analysis.
if has_churn_target:
    churn_df = df[df["_churn_flag"].notna()].copy()
else:
    churn_df = df.copy()

if churn_df.empty:
    st.warning("No valid records are available for analysis.")
    st.stop()

st.caption(f"Active Dataset: {dataset_name}")
st.caption(f"Total Dataset Records: {len(df):,}")

st.write(
    "Explore business performance, customer behaviour, "
    "value distribution and retention patterns using the "
    "currently selected dataset."
)

st.divider()


# =====================================
# DYNAMIC FILTERS
# =====================================

st.sidebar.header("Business Analysis Filters")

filtered_df = churn_df.copy()

filter_columns = []

if category_column and category_column in churn_df.columns:
    filter_columns.append(category_column)

for column in churn_df.select_dtypes(
    include=["object", "category", "bool"]
).columns:

    if column in filter_columns or column in {
        target_column,
        id_column,
        "_churn_flag",
        "_churn_status"
    }:
        continue

    if churn_df[column].nunique(dropna=True) <= 30:
        filter_columns.append(column)

filter_columns = filter_columns[:4]

for column in filter_columns:

    options = sorted(
        churn_df[column].dropna().unique().tolist(),
        key=str
    )

    key = f"bi_filter_{dataset_key}_{column}"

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
            f"bi_filter_{dataset_key}_{column}",
            None
        )

    st.rerun()

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# =====================================
# BUSINESS METRICS
# =====================================

total_records = len(filtered_df)

numeric_columns = [
    column
    for column in filtered_df.select_dtypes(include="number").columns
    if column not in {"_churn_flag"}
]

if is_numeric(filtered_df, financial_column):
    value_column = financial_column
else:
    value_column = next(
        (column for column in numeric_columns if column != id_column),
        None
    )

total_value = (
    pd.to_numeric(filtered_df[value_column], errors="coerce").sum()
    if value_column else None
)

average_value = (
    pd.to_numeric(filtered_df[value_column], errors="coerce").mean()
    if value_column else None
)

if has_churn_target:

    churned = filtered_df[filtered_df["_churn_flag"] == 1]
    retained = filtered_df[filtered_df["_churn_flag"] == 0]

    churned_count = len(churned)
    retained_count = len(retained)

    churn_rate = churned_count / total_records * 100
    retention_rate = retained_count / total_records * 100

    churned_value = (
        pd.to_numeric(churned[value_column], errors="coerce").sum()
        if value_column else None
    )

    retained_value = (
        pd.to_numeric(retained[value_column], errors="coerce").sum()
        if value_column else None
    )


# =====================================
# KPI DISPLAY
# =====================================

st.subheader("Business Performance Overview")

if has_churn_target:

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Churned Records", f"{churned_count:,}")
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Retention Rate", f"{retention_rate:.2f}%")

else:

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Total Columns", f"{len(filtered_df.columns):,}")

    c3.metric(
        f"Total {value_column}" if value_column else "Numeric Fields",
        f"{total_value:,.2f}" if total_value is not None else f"{len(numeric_columns)}"
    )

    c4.metric(
        f"Average {value_column}" if value_column else "Missing Values",
        f"{average_value:,.2f}"
        if average_value is not None
        else f"{int(filtered_df.isna().sum().sum()):,}"
    )

if not has_churn_target:
    st.info(
        "No confirmed churn target is configured. "
        "General business analytics are available, but churn-specific "
        "metrics and recommendations are disabled."
    )

st.caption(
    f"Analysis based on {total_records:,} records matching the selected filters."
)

st.divider()


# =====================================
# ANALYSIS TABS
# =====================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Value Analysis",
    "📊 Category Analysis",
    "⚠️ Risk Analysis",
    "💡 Recommendations",
    "👥 Business Records"
])


# =====================================
# TAB 1: VALUE ANALYSIS
# =====================================

with tab1:

    st.subheader("Value and Numeric Analysis")

    if value_column:

        value_data = filtered_df.copy()

        value_data[value_column] = pd.to_numeric(
            value_data[value_column],
            errors="coerce"
        )

        value_data = value_data.dropna(subset=[value_column])

        if not value_data.empty:

            col1, col2 = st.columns(2)

            with col1:

                fig = px.histogram(
                    value_data,
                    x=value_column,
                    title=f"Distribution of {value_column}",
                    color_discrete_sequence=[COLORS["blue"]]
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            with col2:

                fig = px.box(
                    value_data,
                    y=value_column,
                    title=f"{value_column} Spread",
                    color_discrete_sequence=[COLORS["purple"]]
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            st.subheader("Value Summary")

            summary = value_data[value_column].describe().reset_index()
            summary.columns = ["Metric", "Value"]

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            if has_churn_target:

                st.subheader("Value Associated with Customer Status")

                status_values = pd.DataFrame({
                    "Status": ["Retained", "Churned"],
                    "Records": [retained_count, churned_count],
                    "Value": [retained_value, churned_value]
                })

                fig = px.bar(
                    status_values,
                    x="Status",
                    y="Value",
                    color="Status",
                    text_auto=".2s",
                    color_discrete_map={
                        "Retained": COLORS["green"],
                        "Churned": COLORS["red"]
                    },
                    title=f"{value_column} by Customer Status"
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

                st.caption(
                    "These are observed historical values, not a forecast "
                    "of future revenue loss."
                )

        else:
            st.info("No valid numeric values are available.")

    else:
        st.info(
            "No suitable numeric value field is available. "
            "Map a financial or value-related field in Dataset Manager."
        )


# =====================================
# TAB 2: CATEGORY ANALYSIS
# =====================================

with tab2:

    st.subheader("Category-wise Business Performance")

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
            "Select Business Category",
            categorical_columns,
            index=default_index,
            key=f"bi_category_{dataset_key}"
        )

        category_data = make_summary(
            filtered_df,
            selected_category,
            has_churn_target
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                category_data,
                x=selected_category,
                y="Total_Records",
                color=selected_category,
                text_auto=True,
                title=f"Records by {selected_category}"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with col2:

            if has_churn_target:

                fig = px.bar(
                    category_data.sort_values(
                        "Churn_Rate",
                        ascending=False
                    ),
                    x=selected_category,
                    y="Churn_Rate",
                    color="Churn_Rate",
                    text_auto=".1f",
                    color_continuous_scale="Reds",
                    title=f"Churn Rate by {selected_category}"
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            elif value_column:

                value_summary = filtered_df.groupby(
                    selected_category,
                    dropna=False
                )[value_column].mean().reset_index()

                fig = px.bar(
                    value_summary,
                    x=selected_category,
                    y=value_column,
                    title=f"Average {value_column} by Category"
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            else:
                st.info("No additional numeric metric is available.")

        st.subheader("Category Performance Table")

        st.dataframe(
            category_data,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No suitable categorical columns are available.")


# =====================================
# TAB 3: RISK ANALYSIS
# =====================================

with tab3:

    st.subheader("Business Risk Indicators")

    if has_churn_target:

        risk_columns = [
            column
            for column in categorical_columns
        ]

        risk_results = []

        for column in risk_columns:

            grouped = make_summary(
                filtered_df,
                column,
                True
            )

            grouped = grouped.rename(
                columns={column: "Category"}
            )

            grouped["Factor"] = column

            risk_results.append(grouped)

        if risk_results:

            risk_df = pd.concat(
                risk_results,
                ignore_index=True
            )

            risk_df = risk_df.sort_values(
                "Churn_Rate",
                ascending=False
            )

            fig = px.bar(
                risk_df.head(30),
                x="Category",
                y="Churn_Rate",
                color="Factor",
                barmode="group",
                title="Historical Churn Rate Across Business Factors",
                text_auto=".1f"
            )

            st.plotly_chart(
                style_chart(fig, 450),
                use_container_width=True
            )

            st.dataframe(
                risk_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "These groups show historical associations. "
                "They do not prove that a factor causes churn."
            )

        else:
            st.info("No suitable categorical risk factors are available.")

    else:

        st.info(
            "Churn-based risk analysis is unavailable because "
            "no confirmed churn target is configured."
        )

        if value_column:

            st.subheader("Numeric Distribution and Outliers")

            fig = px.box(
                filtered_df,
                y=value_column,
                title=f"Distribution of {value_column}"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


# =====================================
# TAB 4: RECOMMENDATIONS
# =====================================

with tab4:

    st.subheader("🎯 Automated Business Recommendations")

    if has_churn_target:

        recommendations = []

        for column in categorical_columns:

            grouped = make_summary(
                filtered_df,
                column,
                True
            )

            grouped = grouped[
                grouped["Total_Records"] >= 2
            ]

            if grouped.empty:
                continue

            highest = grouped.sort_values(
                "Churn_Rate",
                ascending=False
            ).iloc[0]

            recommendations.append(
                (
                    column,
                    highest[column],
                    highest["Churn_Rate"],
                    highest["Total_Records"]
                )
            )

        recommendations.sort(
            key=lambda item: item[2],
            reverse=True
        )

        if recommendations:

            for column, category, rate, count in recommendations[:5]:

                st.info(
                    f"**{column}: {category}** — "
                    f"Observed churn rate is {rate:.2f}% "
                    f"across {int(count):,} records. "
                    "Review this group’s customer experience "
                    "and investigate possible retention improvements."
                )

        else:
            st.info("Not enough category data for recommendations.")

    else:

        st.info(
            "Churn-specific recommendations are disabled. "
            "General recommendations based on available data:"
        )

        st.write(
            "- Review missing values and inconsistent categories."
        )

        st.write(
            "- Compare numeric values across available customer groups."
        )

        st.write(
            "- Investigate unusually high or low value distributions."
        )

        st.write(
            "- Use the Data Quality page to review dataset reliability."
        )


# =====================================
# TAB 5: BUSINESS RECORDS
# =====================================

with tab5:

    st.subheader("Business Records")

    st.caption(
        f"Displaying {len(filtered_df):,} records from {dataset_name}."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Business Records (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="ChurnWatch_Business_Records.csv",
        mime="text/csv",
        key=f"download_business_csv_{dataset_key}"
    )


# =====================================
# BUSINESS PERFORMANCE SUMMARY
# =====================================

st.divider()

st.subheader("📊 Business Performance Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.markdown("**Dataset Overview**")
    st.write(f"Dataset: **{dataset_name}**")
    st.write(f"Total records: **{total_records:,}**")
    st.write(f"Available columns: **{len(filtered_df.columns):,}**")

    if value_column:
        st.write(f"Total {value_column}: **{total_value:,.2f}**")
        st.write(f"Average {value_column}: **{average_value:,.2f}**")

with summary_col2:

    st.markdown("**Customer Retention Overview**")

    if has_churn_target:

        st.write(f"Churned records: **{churned_count:,}**")
        st.write(f"Retained records: **{retained_count:,}**")
        st.write(f"Churn rate: **{churn_rate:.2f}%**")
        st.write(f"Retention rate: **{retention_rate:.2f}%**")

        if value_column:
            st.write(f"Value associated with churned records: **{churned_value:,.2f}**")

    else:
        st.write("Churn target: **Not configured**")
        st.write("Churn metrics: **Unavailable**")


# =====================================
# PDF REPORT STATUS
# =====================================

st.divider()

st.subheader("📄 Download Business Report")

st.info(
    "PDF report generation will be enabled after the report generator "
    "is updated to support dynamic dataset columns and optional churn targets."
)

st.divider()

st.caption(
    "ChurnWatch | Universal Business Intelligence Platform"
)

st.caption(
    "Powered by Python, Streamlit, Pandas and Plotly"
)
