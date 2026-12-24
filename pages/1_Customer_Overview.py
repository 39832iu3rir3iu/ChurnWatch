
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data as load_cleaned_data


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

COLORS = {
    "Yes": "#F87171",
    "No": "#2DD4BF",
    "Male": "#60A5FA",
    "Female": "#FBBF24",
    "Primary": "#3B82F6"
}

BACKGROUND = "#0E1117"


def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_dark",
        height=height,

        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,

        margin=dict(
            l=25,
            r=25,
            t=65,
            b=25
        ),

        font=dict(
            family="Arial",
            size=12,
            color="#E5E7EB"
        ),

        title_font=dict(
            size=16,
            color="#FFFFFF"
        ),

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
# LOAD CUSTOMER DATA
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

    st.error(
        f"Unable to load customer data: {error}"
    )

    st.stop()


# ==========================================
# DATA VALIDATION
# ==========================================

required_columns = [
    "customerID",
    "gender",
    "Contract",
    "Churn",
    "tenure",
    "MonthlyCharges"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


df = df.copy()

df["tenure"] = pd.to_numeric(
    df["tenure"],
    errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.divider()

st.sidebar.subheader("Dashboard Filters")

st.sidebar.caption(
    "Filter customer data by contract and gender."
)

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

gender_options = sorted(
    df["gender"].dropna().unique().tolist()
)


# Initialize filter state

if "contract_filter" not in st.session_state:

    st.session_state["contract_filter"] = contract_options

if "gender_filter" not in st.session_state:

    st.session_state["gender_filter"] = gender_options


# Reset callback

def reset_filters():

    st.session_state["contract_filter"] = contract_options

    st.session_state["gender_filter"] = gender_options


st.sidebar.button(
    "↻ Reset Filters",
    use_container_width=True,
    on_click=reset_filters
)


selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    options=contract_options,
    key="contract_filter"
)

selected_gender = st.sidebar.multiselect(
    "Gender",
    options=gender_options,
    key="gender_filter"
)


st.sidebar.divider()

st.sidebar.caption(
    "ChurnWatch | Customer Analytics"
)


# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df[
    df["Contract"].isin(selected_contracts)
    & df["gender"].isin(selected_gender)
].copy()


# ==========================================
# PAGE HEADER
# ==========================================

st.title("👥 Customer Overview")

st.markdown(
    "Explore customer demographics, retention performance, "
    "contract distribution and customer churn behaviour."
)

st.divider()


# ==========================================
# EMPTY FILTER HANDLING
# ==========================================

total_customers = len(filtered_df)

if total_customers == 0:

    st.warning(
        "No customers match the selected filters. "
        "Please adjust your dashboard filters."
    )

    st.stop()


# ==========================================
# KPI CALCULATIONS
# ==========================================

churned = filtered_df[
    filtered_df["Churn"] == "Yes"
]

retained = filtered_df[
    filtered_df["Churn"] == "No"
]

churn_count = len(churned)

retained_count = len(retained)

churn_rate = (
    churn_count / total_customers * 100
)

retention_rate = (
    retained_count / total_customers * 100
)

average_tenure = filtered_df["tenure"].mean()

average_monthly_charge = filtered_df[
    "MonthlyCharges"
].mean()


# ==========================================
# KPI CARDS
# ==========================================

st.subheader("Customer Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Total Customers",
        value=f"{total_customers:,}"
    )

with col2:

    st.metric(
        label="Active Customers",
        value=f"{retained_count:,}"
    )

with col3:

    st.metric(
        label="Churned Customers",
        value=f"{churn_count:,}"
    )

with col4:

    st.metric(
        label="Churn Rate",
        value=f"{churn_rate:.2f}%"
    )


st.divider()


# ==========================================
# ANALYTICS TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Customer Distribution",
    "📉 Churn Analysis",
    "⏳ Tenure Analysis",
    "📋 Customer Records"
])


# ==========================================
# TAB 1: CUSTOMER DISTRIBUTION
# ==========================================

with tab1:

    st.subheader("Customer Demographics")

    col1, col2 = st.columns(2)

    # Contract Distribution

    with col1:

        contract_data = (
            filtered_df["Contract"]
            .value_counts()
            .rename_axis("Contract")
            .reset_index(name="Customers")
        )

        fig1 = px.pie(
            contract_data,
            names="Contract",
            values="Customers",
            hole=0.55,
            title="Customer Distribution by Contract",
            color_discrete_sequence=[
                "#3B82F6",
                "#14B8A6",
                "#F59E0B"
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

    # Gender Distribution

    with col2:

        gender_data = (
            filtered_df["gender"]
            .value_counts()
            .rename_axis("Gender")
            .reset_index(name="Customers")
        )

        fig2 = px.bar(
            gender_data,
            x="Gender",
            y="Customers",
            color="Gender",
            title="Customer Distribution by Gender",
            text_auto=True,
            color_discrete_map={
                "Male": COLORS["Male"],
                "Female": COLORS["Female"]
            }
        )

        fig2.update_traces(
            textposition="outside",
            textfont_color="white"
        )

        st.plotly_chart(
            style_chart(fig2),
            use_container_width=True
        )

    st.divider()

    st.subheader("Demographic Summary")

    col1, col2 = st.columns(2)

    col1.metric(
        "Male Customers",
        f"{(filtered_df['gender'] == 'Male').sum():,}"
    )

    col2.metric(
        "Female Customers",
        f"{(filtered_df['gender'] == 'Female').sum():,}"
    )


# ==========================================
# TAB 2: CHURN ANALYSIS
# ==========================================

with tab2:

    st.subheader("Customer Churn Performance")

    col1, col2 = st.columns(2)

    # Churn Distribution

    with col1:

        churn_data = (
            filtered_df["Churn"]
            .value_counts()
            .rename_axis("Churn Status")
            .reset_index(name="Customers")
        )

        fig3 = px.pie(
            churn_data,
            names="Churn Status",
            values="Customers",
            hole=0.55,
            title="Retained vs Churned Customers",
            color="Churn Status",
            color_discrete_map=COLORS
        )

        fig3.update_traces(
            textposition="inside",
            textinfo="percent+label",
            textfont_color="white"
        )

        st.plotly_chart(
            style_chart(fig3),
            use_container_width=True
        )

    # Contract-wise Churn

    with col2:

        contract_churn = pd.crosstab(
            filtered_df["Contract"],
            filtered_df["Churn"],
            normalize="index"
        ).reset_index()

        contract_churn = contract_churn.melt(
            id_vars="Contract",
            var_name="Churn Status",
            value_name="Churn Percentage"
        )

        fig4 = px.bar(
            contract_churn,
            x="Contract",
            y="Churn Percentage",
            color="Churn Status",
            barmode="group",
            title="Churn Rate by Contract",
            color_discrete_map=COLORS
        )

        fig4.update_yaxes(
            tickformat=".0%",
            title="Customer Percentage"
        )

        st.plotly_chart(
            style_chart(fig4),
            use_container_width=True
        )

    st.divider()

    st.subheader("Retention Performance")

    col1, col2 = st.columns(2)

    col1.metric(
        "Customer Retention Rate",
        f"{retention_rate:.2f}%"
    )

    col2.metric(
        "Customer Churn Rate",
        f"{churn_rate:.2f}%"
    )


# ==========================================
# TAB 3: TENURE ANALYSIS
# ==========================================

with tab3:

    st.subheader("Customer Tenure Overview")

    # Tenure Distribution

    fig5 = px.histogram(
        filtered_df,
        x="tenure",
        color="Churn",
        nbins=20,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map=COLORS,
        title="Customer Tenure Distribution"
    )

    fig5.update_layout(
        xaxis_title="Customer Tenure (Months)",
        yaxis_title="Number of Customers"
    )

    st.plotly_chart(
        style_chart(fig5, height=420),
        use_container_width=True
    )

    st.divider()

    # Tenure KPIs

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Customer Tenure",
        f"{average_tenure:.1f} Months"
        if pd.notna(average_tenure)
        else "N/A"
    )

    churned_tenure = churned["tenure"].mean()

    col2.metric(
        "Average Churned Customer Tenure",
        f"{churned_tenure:.1f} Months"
        if pd.notna(churned_tenure)
        else "N/A"
    )

    # Average Tenure Comparison

    tenure_comparison = (
        filtered_df.groupby("Churn")["tenure"]
        .mean()
        .reset_index()
    )

    fig6 = px.bar(
        tenure_comparison,
        x="Churn",
        y="tenure",
        color="Churn",
        color_discrete_map=COLORS,
        title="Average Tenure by Churn Status",
        text_auto=".1f"
    )

    fig6.update_layout(
        xaxis_title="Customer Status",
        yaxis_title="Average Tenure (Months)"
    )

    st.plotly_chart(
        style_chart(fig6),
        use_container_width=True
    )


# ==========================================
# TAB 4: CUSTOMER RECORDS
# ==========================================

with tab4:

    st.subheader("Customer Records")

    st.caption(
        f"Displaying {total_customers:,} filtered customer records."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Customer Records",
        data=csv_data,
        file_name="churnwatch_customer_overview.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# CUSTOMER PERFORMANCE INSIGHTS
# ==========================================

st.divider()

st.header("💡 Customer Performance Insights")

insight_col1, insight_col2 = st.columns(2)

with insight_col1:

    st.info(
        f"**Retention Insight**\n\n"
        f"{retained_count:,} customers are retained, "
        f"representing {retention_rate:.2f}% "
        f"of the selected customer base."
    )

with insight_col2:

    st.info(
        f"**Churn Insight**\n\n"
        f"{churn_count:,} customers have churned, "
        f"representing {churn_rate:.2f}% "
        f"of the selected customer base."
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
