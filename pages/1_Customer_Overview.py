
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Overview | ChurnWatch",
    page_icon="👥",
    layout="wide"
)


# ==========================================
# THEME CONFIGURATION
# ==========================================

BACKGROUND = "#0E1117"

COLORS = {
    "Churned": "#F87171",
    "Retained": "#2DD4BF",
    "Primary": "#3B82F6"
}


def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        margin=dict(l=25, r=25, t=65, b=25),
        font=dict(
            family="Arial",
            size=12,
            color="#E5E7EB"
        ),
        title_font=dict(size=16, color="#FFFFFF"),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="#1F2937",
            font_size=12,
            font_color="#FFFFFF"
        ),
        xaxis=dict(
            gridcolor="#303642",
            zerolinecolor="#303642"
        ),
        yaxis=dict(
            gridcolor="#303642",
            zerolinecolor="#303642"
        )
    )

    return fig


# ==========================================
# LOAD ACTIVE DATASET
# ==========================================

try:
    df, config = get_active_dataset()

    if df is None or df.empty:
        st.warning(
            "Please select or upload a dataset from the Home page."
        )
        st.stop()

except Exception as error:
    st.error(f"Unable to load active dataset: {error}")
    st.stop()
# ==========================================
# PAGE HEADER
# ==========================================

st.title("👥 Customer Overview")

dataset_name = config["dataset_name"] if config else "Uploaded Dataset"

st.caption(f"Active Dataset: {dataset_name}")

st.markdown(
    "Explore dataset distribution, churn performance, "
    "customer segments and available business metrics."
)

st.divider()


# ==========================================
# DATASET CONFIGURATION
# ==========================================

target_column = config.get("target_column") if config else None
category_column = config.get("category_column") if config else None
duration_column = config.get("duration_column") if config else None
financial_column = config.get("financial_column") if config else None
id_column = config.get("id_column") if config else None

has_target = (
    config is not None
    and config.get("has_churn_target", False)
    and target_column is not None
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

has_category = (
    category_column is not None
    and category_column in df.columns
)

has_duration = (
    duration_column is not None
    and duration_column in df.columns
)

has_financial = (
    financial_column is not None
    and financial_column in df.columns
)

analysis_df = df.copy()


# Convert optional numeric fields

if has_duration:

    analysis_df[duration_column] = pd.to_numeric(
        analysis_df[duration_column],
        errors="coerce"
    )

if has_financial:

    analysis_df[financial_column] = pd.to_numeric(
        analysis_df[financial_column],
        errors="coerce"
    )


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filters")

filtered_df = analysis_df.copy()

if has_category:

    category_options = sorted(
        filtered_df[category_column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_categories = st.sidebar.multiselect(
        f"Filter by {category_column}",
        options=category_options,
        default=category_options,
        key=f"overview_category_{config.get('dataset_key', 'default')}_{category_column}"
    )

    filtered_df = filtered_df[
        filtered_df[category_column]
        .astype(str)
        .isin(selected_categories)
    ]

st.sidebar.caption("Filters apply to the current dataset.")

st.sidebar.divider()
st.sidebar.caption("ChurnWatch | Universal Analytics")


# ==========================================
# EMPTY FILTER HANDLING
# ==========================================

total_records = len(filtered_df)

if total_records == 0:

    st.warning(
        "No records match the selected filters. "
        "Please adjust your filters."
    )

    st.stop()


# ==========================================
# KPI CALCULATIONS
# ==========================================

if has_target:

    churned_count = int(
        (filtered_df["_churn_flag"] == 1).sum()
    )

    retained_count = int(
        (filtered_df["_churn_flag"] == 0).sum()
    )

    labelled_records = churned_count + retained_count

    churn_rate = (
        churned_count / labelled_records * 100
        if labelled_records > 0 else 0
    )

    retention_rate = (
        retained_count / labelled_records * 100
        if labelled_records > 0 else 0
    )

else:

    churned_count = None
    retained_count = None
    churn_rate = None
    retention_rate = None


average_duration = (
    filtered_df[duration_column].mean()
    if has_duration else None
)

average_financial = (
    filtered_df[financial_column].mean()
    if has_financial else None
)


# ==========================================
# KPI CARDS
# ==========================================

st.subheader("Dataset Performance")

kpi_columns = st.columns(4)

with kpi_columns[0]:

    st.metric(
        "Total Records",
        f"{total_records:,}"
    )

with kpi_columns[1]:

    if has_target:
        st.metric(
            "Churned Records",
            f"{churned_count:,}"
        )
    else:
        st.metric("Churned Records", "N/A")

with kpi_columns[2]:

    if has_target:
        st.metric(
            "Retained Records",
            f"{retained_count:,}"
        )
    else:
        st.metric("Retained Records", "N/A")

with kpi_columns[3]:

    if has_target:
        st.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )
    else:
        st.metric("Churn Rate", "N/A")


if not has_target:

    st.info(
        "A valid binary target column is not configured. "
        "Dataset overview and available field analysis are shown, "
        "but churn-specific metrics are unavailable."
    )


st.divider()


# ==========================================
# ANALYTICS TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset Distribution",
    "📉 Churn Analysis",
    "⏳ Duration Analysis",
    "📋 Records"
])


# ==========================================
# TAB 1: DATASET DISTRIBUTION
# ==========================================

with tab1:

    st.subheader("Dataset Distribution")

    if has_category:

        category_data = (
            filtered_df[category_column]
            .astype(str)
            .value_counts()
            .rename_axis(category_column)
            .reset_index(name="Records")
        )

        fig1 = px.pie(
            category_data,
            names=category_column,
            values="Records",
            hole=0.55,
            title=f"Distribution by {category_column}",
            color_discrete_sequence=[
                "#3B82F6",
                "#14B8A6",
                "#F59E0B",
                "#A78BFA",
                "#F87171"
            ]
        )

        fig1.update_traces(
            textposition="inside",
            textinfo="percent+label",
            textfont_color="white"
        )

        st.plotly_chart(
            style_chart(fig1),
            use_container_width=True
        )

        st.subheader("Category Summary")

        st.dataframe(
            category_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No category column is configured. "
            "Select a category field in the Dataset Manager "
            "to enable distribution analysis."
        )


# ==========================================
# TAB 2: CHURN ANALYSIS
# ==========================================

with tab2:

    st.subheader("Churn / Dropout Performance")

    if has_target:

        churn_data = (
            filtered_df["_churn_status"]
            .dropna()
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Records")
        )

        col1, col2 = st.columns(2)

        with col1:

            fig2 = px.pie(
                churn_data,
                names="Status",
                values="Records",
                hole=0.55,
                title="Retained vs Churned",
                color="Status",
                color_discrete_map=COLORS
            )

            fig2.update_traces(
                textposition="inside",
                textinfo="percent+label",
                textfont_color="white"
            )

            st.plotly_chart(
                style_chart(fig2),
                use_container_width=True
            )

        with col2:

            st.metric(
                "Retention Rate",
                f"{retention_rate:.2f}%"
            )

            st.metric(
                "Churn Rate",
                f"{churn_rate:.2f}%"
            )

            st.metric(
                "Labelled Records",
                f"{churned_count + retained_count:,}"
            )

        if has_category:

            st.divider()

            st.subheader(
                f"Churn Rate by {category_column}"
            )

            category_churn = (
                filtered_df
                .dropna(subset=["_churn_status"])
                .groupby(category_column, observed=True)["_churn_flag"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            fig3 = px.bar(
                category_churn,
                x=category_column,
                y="Churn Rate",
                color="Churn Rate",
                title=f"Churn Rate by {category_column}",
                text_auto=".1f",
                color_continuous_scale="Reds"
            )

            fig3.update_layout(
                yaxis_title="Churn Rate (%)"
            )

            st.plotly_chart(
                style_chart(fig3),
                use_container_width=True
            )

    else:

        st.info(
            "Churn analysis requires a configured binary target "
            "column. Select it from the Dataset Manager."
        )


# ==========================================
# TAB 3: DURATION ANALYSIS
# ==========================================

with tab3:

    st.subheader("Duration Analysis")

    if has_duration:

        duration_data = filtered_df.dropna(
            subset=[duration_column]
        )

        if has_target:

            fig4 = px.histogram(
                duration_data,
                x=duration_column,
                color="_churn_status",
                nbins=20,
                barmode="overlay",
                opacity=0.75,
                color_discrete_map=COLORS,
                title=f"Distribution by {duration_column}"
            )

        else:

            fig4 = px.histogram(
                duration_data,
                x=duration_column,
                nbins=20,
                title=f"Distribution of {duration_column}",
                color_discrete_sequence=["#3B82F6"]
            )

        fig4.update_layout(
            xaxis_title=duration_column,
            yaxis_title="Number of Records"
        )

        st.plotly_chart(
            style_chart(fig4, height=420),
            use_container_width=True
        )

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric(
            f"Average {duration_column}",
            f"{average_duration:.2f}"
            if pd.notna(average_duration)
            else "N/A"
        )

        if has_target:

            churned_duration = filtered_df.loc[
                filtered_df["_churn_flag"] == 1,
                duration_column
            ].mean()

            col2.metric(
                "Average Duration of Churned Records",
                f"{churned_duration:.2f}"
                if pd.notna(churned_duration)
                else "N/A"
            )

            duration_comparison = (
                filtered_df
                .dropna(subset=["_churn_status"])
                .groupby("_churn_status")[duration_column]
                .mean()
                .reset_index()
            )

            fig5 = px.bar(
                duration_comparison,
                x="_churn_status",
                y=duration_column,
                color="_churn_status",
                color_discrete_map=COLORS,
                title=f"Average {duration_column} by Status",
                text_auto=".2f"
            )

            st.plotly_chart(
                style_chart(fig5),
                use_container_width=True
            )

        else:

            col2.metric(
                "Duration Records",
                f"{duration_data[duration_column].notna().sum():,}"
            )

    else:

        st.info(
            "No duration column is configured. "
            "Select a duration or tenure field in the Dataset Manager."
        )


# ==========================================
# FINANCIAL SUMMARY
# ==========================================

if has_financial:

    st.divider()

    st.subheader("Financial Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        f"Average {financial_column}",
        f"{average_financial:,.2f}"
        if pd.notna(average_financial)
        else "N/A"
    )

    col2.metric(
        f"Total {financial_column}",
        f"{filtered_df[financial_column].sum():,.2f}"
    )


# ==========================================
# TAB 4: RECORDS
# ==========================================

with tab4:

    st.subheader("Dataset Records")

    st.caption(
        f"Displaying {total_records:,} filtered records."
    )

    display_df = filtered_df.drop(
        columns=["_churn_flag", "_churn_status"],
        errors="ignore"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Filtered Records",
        data=csv_data,
        file_name="churnwatch_filtered_records.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# BUSINESS INSIGHTS
# ==========================================

st.divider()

st.header("💡 Dataset Insights")

col1, col2 = st.columns(2)

with col1:

    st.info(
        f"**Dataset Summary**\n\n"
        f"The selected dataset contains {total_records:,} records "
        f"and {len(display_df.columns)} columns."
    )

with col2:

    if has_target:

        st.info(
            f"**Churn Summary**\n\n"
            f"{churned_count:,} records are labelled as churned, "
            f"representing {churn_rate:.2f}% of labelled records."
        )

    else:

        st.info(
            "**Churn Summary**\n\n"
            "Churn insights are unavailable because a valid "
            "binary target column has not been configured."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Universal Customer & Student Churn Intelligence Platform"
)

st.caption(
    "Powered by Python, Streamlit, MySQL, Pandas and Plotly"
)
