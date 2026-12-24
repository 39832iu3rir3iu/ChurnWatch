
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data as load_cleaned_data


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segments | ChurnWatch",
    page_icon="👥",
    layout="wide"
)


# ==========================================
# CHART THEME
# ==========================================

COLORS = {
    "Yes": "#EF4444",
    "No": "#10B981",
    "Primary": "#3B82F6",
    "Secondary": "#8B5CF6",
    "Warning": "#F59E0B"
}


def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=25, r=25, t=65, b=35),
        font=dict(
            family="Arial",
            size=12,
            color="#334155"
        ),
        title_font=dict(
            size=17,
            color="#1E293B"
        ),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="white",
            font_size=12
        )
    )

    return fig


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data(ttl=300)
def load_data():

    return load_cleaned_data(source="mysql")


try:

    df = load_data()

    if df is None or df.empty:
        st.warning("No customer data available.")
        st.stop()

except Exception as error:

    st.error(f"Unable to load customer data: {error}")
    st.stop()


# ==========================================
# DATA VALIDATION
# ==========================================

required_columns = [
    "customerID",
    "tenure",
    "MonthlyCharges",
    "Churn",
    "Contract"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:

    st.error(f"Missing required columns: {missing}")
    st.stop()


df = df.copy()

df["tenure"] = pd.to_numeric(
    df["tenure"], errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df = df.dropna(
    subset=["tenure", "MonthlyCharges"]
)

if df.empty:

    st.warning("No valid customer records available.")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("👥 Customer Segments")

st.sidebar.caption("CUSTOMER SEGMENTATION ANALYTICS")

st.sidebar.divider()

st.sidebar.subheader("Segmentation Filters")

contracts = sorted(
    df["Contract"].dropna().unique().tolist()
)

churn_options = sorted(
    df["Churn"].dropna().unique().tolist()
)

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    options=contracts,
    default=contracts,
    key="segment_contract_filter"
)

selected_churn = st.sidebar.multiselect(
    "Customer Status",
    options=churn_options,
    default=churn_options,
    key="segment_churn_filter"
)

st.sidebar.divider()

if st.sidebar.button(
    "Reset Filters",
    use_container_width=True
):

    st.session_state["segment_contract_filter"] = contracts
    st.session_state["segment_churn_filter"] = churn_options

    st.rerun()


# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df[
    df["Contract"].isin(selected_contracts)
    & df["Churn"].isin(selected_churn)
].copy()


# ==========================================
# HEADER
# ==========================================

st.title("👥 Customer Segmentation")

st.markdown(
    """
    Identify meaningful customer groups based on tenure,
    spending behaviour and retention patterns.

    Explore customer value, loyalty and churn performance
    to support data-driven business decisions.
    """
)

st.divider()


if filtered_df.empty:

    st.warning(
        "No customers match the selected filters. "
        "Please change your filter selection."
    )

    st.stop()


# ==========================================
# TENURE SEGMENTATION
# ==========================================

filtered_df["Tenure Segment"] = pd.cut(
    filtered_df["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=[
        "New (0-12 Months)",
        "Growing (13-24 Months)",
        "Established (25-48 Months)",
        "Loyal (49+ Months)"
    ]
)


# ==========================================
# SPENDING SEGMENTATION
# ==========================================

# Rank-based segmentation handles tied values safely.

spending_percentile = filtered_df[
    "MonthlyCharges"
].rank(method="average", pct=True)

filtered_df["Spending Segment"] = pd.cut(
    spending_percentile,
    bins=[0, 0.33, 0.66, 1.0],
    labels=[
        "Low Spending",
        "Medium Spending",
        "High Spending"
    ],
    include_lowest=True
)


# ==========================================
# COMBINED CUSTOMER SEGMENT
# ==========================================

filtered_df["Customer Segment"] = (
    filtered_df["Tenure Segment"].astype(str)
    + " | "
    + filtered_df["Spending Segment"].astype(str)
)


# ==========================================
# KPI CALCULATIONS
# ==========================================

total_customers = len(filtered_df)

high_spenders = filtered_df[
    filtered_df["Spending Segment"] == "High Spending"
]

loyal_customers = filtered_df[
    filtered_df["Tenure Segment"] == "Loyal (49+ Months)"
]

churned_customers = filtered_df[
    filtered_df["Churn"] == "Yes"
]

churn_rate = (
    len(churned_customers) / total_customers * 100
)

average_charges = filtered_df["MonthlyCharges"].mean()


# ==========================================
# KPI DISPLAY
# ==========================================

st.subheader("Segmentation Performance")

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

with c2:

    st.metric(
        "High Spending Customers",
        f"{len(high_spenders):,}"
    )

with c3:

    st.metric(
        "Loyal Customers",
        f"{len(loyal_customers):,}"
    )

with c4:

    st.metric(
        "Overall Churn Rate",
        f"{churn_rate:.2f}%"
    )

st.divider()


# ==========================================
# ANALYTICS TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Tenure Analysis",
    "💰 Spending Analysis",
    "🎯 Segment Churn",
    "⭐ High Value Customers",
    "📋 Segment Records"
])


# ==========================================
# TAB 1: TENURE ANALYSIS
# ==========================================

with tab1:

    st.subheader("Customer Distribution by Tenure")

    tenure_data = (
        filtered_df["Tenure Segment"]
        .value_counts(sort=False)
        .rename_axis("Tenure Segment")
        .reset_index(name="Customers")
    )

    fig1 = px.bar(
        tenure_data,
        x="Tenure Segment",
        y="Customers",
        color="Tenure Segment",
        text_auto=True,
        title="Customer Distribution Across Tenure Groups",
        color_discrete_sequence=[
            "#3B82F6",
            "#14B8A6",
            "#8B5CF6",
            "#F59E0B"
        ]
    )

    fig1.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        style_chart(fig1),
        use_container_width=True
    )

    st.divider()

    st.subheader("Tenure-wise Customer Summary")

    tenure_summary = filtered_df.groupby(
        "Tenure Segment",
        observed=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Average_Charges=("MonthlyCharges", "mean"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    tenure_summary["Churn_Rate"] = (
        tenure_summary["Churned_Customers"]
        / tenure_summary["Total_Customers"].replace(0, float("nan"))
    ) * 100

    st.dataframe(
        tenure_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 2: SPENDING ANALYSIS
# ==========================================

with tab2:

    st.subheader("Customer Spending Behaviour")

    spending_data = (
        filtered_df["Spending Segment"]
        .value_counts(sort=False)
        .rename_axis("Spending Segment")
        .reset_index(name="Customers")
    )

    fig2 = px.pie(
        spending_data,
        names="Spending Segment",
        values="Customers",
        hole=0.55,
        title="Customer Distribution by Spending",
        color="Spending Segment",
        color_discrete_map={
            "Low Spending": "#10B981",
            "Medium Spending": "#3B82F6",
            "High Spending": "#F59E0B"
        }
    )

    fig2.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    st.plotly_chart(
        style_chart(fig2),
        use_container_width=True
    )

    st.divider()

    spending_summary = filtered_df.groupby(
        "Spending Segment",
        observed=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Average_Monthly_Charges=("MonthlyCharges", "mean"),
        Average_Tenure=("tenure", "mean")
    ).reset_index()

    st.subheader("Spending Segment Details")

    st.dataframe(
        spending_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 3: SEGMENT-WISE CHURN
# ==========================================

with tab3:

    st.subheader("Churn Across Customer Segments")

    segment_analysis = filtered_df.groupby(
        "Customer Segment",
        observed=False
    ).agg(
        Total_Customers=("customerID", "count"),
        Churned_Customers=(
            "Churn",
            lambda x: (x == "Yes").sum()
        ),
        Average_Monthly_Charges=(
            "MonthlyCharges",
            "mean"
        )
    ).reset_index()

    segment_analysis["Churn_Rate"] = (
        segment_analysis["Churned_Customers"]
        / segment_analysis["Total_Customers"].replace(0, float("nan"))
    ) * 100

    segment_analysis = segment_analysis.dropna(
        subset=["Churn_Rate"]
    )

    if not segment_analysis.empty:

        fig3 = px.bar(
            segment_analysis.sort_values(
                "Churn_Rate",
                ascending=False
            ),
            x="Customer Segment",
            y="Churn_Rate",
            color="Churn_Rate",
            text_auto=".1f",
            color_continuous_scale="Reds",
            title="Churn Rate by Combined Customer Segment"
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
            segment_analysis.sort_values(
                "Churn_Rate",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No segment churn data is available.")


# ==========================================
# TAB 4: HIGH VALUE CUSTOMERS
# ==========================================

with tab4:

    st.subheader("High Spending Customer Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "High Spending Customers",
        f"{len(high_spenders):,}"
    )

    col2.metric(
        "Average Monthly Charges",
        f"${high_spenders['MonthlyCharges'].mean():,.2f}"
        if not high_spenders.empty
        else "N/A"
    )

    col3.metric(
        "High Spender Churn Rate",
        f"{(high_spenders['Churn'] == 'Yes').mean() * 100:.2f}%"
        if not high_spenders.empty
        else "N/A"
    )

    st.caption(
        "High spending customers are identified using their "
        "relative spending rank within the filtered population."
    )

    high_value_customers = high_spenders.sort_values(
        by="MonthlyCharges",
        ascending=False
    )

    st.divider()

    st.subheader("High Spending Customer Records")

    st.dataframe(
        high_value_customers[
            [
                "customerID",
                "tenure",
                "MonthlyCharges",
                "Contract",
                "Churn",
                "Tenure Segment",
                "Spending Segment"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 5: CUSTOMER RECORDS
# ==========================================

with tab5:

    st.subheader("Complete Customer Segment Records")

    st.caption(
        f"Displaying {total_customers:,} filtered customers."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Customer Segment Data",
        data=csv_data,
        file_name="churnwatch_customer_segments.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# BUSINESS OBSERVATIONS
# ==========================================

st.divider()

st.header("💡 Customer Segment Insights")

insight_col1, insight_col2 = st.columns(2)

with insight_col1:

    st.info(
        f"**Customer Base:** {total_customers:,} customers "
        f"are included in the current segmentation analysis."
    )

    st.info(
        f"**High Spending Group:** {len(high_spenders):,} "
        f"customers belong to the high spending segment."
    )

with insight_col2:

    st.info(
        f"**Loyal Customers:** {len(loyal_customers):,} "
        f"customers have a tenure of at least 49 months."
    )

    st.info(
        f"**Average Monthly Charges:** "
        f"${average_charges:,.2f} across the filtered customer base."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Intelligence Platform"
)

st.caption(
    "Powered by Python, Streamlit, MySQL, Pandas and Plotly"
)
