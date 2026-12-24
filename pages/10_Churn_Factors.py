
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.churn_factors import calculate_churn_factors


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Churn Factors | ChurnWatch",
    page_icon="📈",
    layout="wide"
)


# =====================================
# CHART STYLING
# =====================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(l=20, r=20, t=65, b=20),
        title_font_size=18,
        legend_title_text=""
    )

    return fig


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def get_analysis_data():

    df = load_data(source="mysql")

    factors = calculate_churn_factors(df)

    return df, factors


try:

    df, factors = get_analysis_data()

except Exception as error:

    st.error(
        f"Unable to load churn analysis: {error}"
    )

    st.stop()


if df is None or df.empty:

    st.warning("No customer data available.")

    st.stop()


if factors is None or factors.empty:

    st.warning("No factor data available.")

    st.stop()


# =====================================
# VALIDATE FACTOR DATA
# =====================================

required_columns = [
    "Factor",
    "Category",
    "Customers",
    "Churned",
    "Churn_Rate"
]

missing_columns = [
    col for col in required_columns
    if col not in factors.columns
]

if missing_columns:

    st.error(
        f"Missing columns in factor analysis: {missing_columns}"
    )

    st.stop()


factors = factors.copy()

for col in ["Customers", "Churned", "Churn_Rate"]:

    factors[col] = pd.to_numeric(
        factors[col],
        errors="coerce"
    )

factors = factors.dropna(
    subset=[
        "Factor",
        "Category",
        "Customers",
        "Churned",
        "Churn_Rate"
    ]
)

if factors.empty:

    st.warning("No valid factor records available.")

    st.stop()


# =====================================
# HEADER
# =====================================

st.title("📈 Customer Churn Factors")

st.caption(
    "Discover customer characteristics associated "
    "with higher historical churn rates."
)

st.divider()


# =====================================
# OVERALL KPI SECTION
# =====================================

total_customers = len(df)

churned_customers = (
    df["Churn"].astype(str).str.strip().str.lower() == "yes"
).sum()

overall_churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0
    else 0
)

total_factors = factors["Factor"].nunique()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

c2.metric(
    "Churned Customers",
    f"{churned_customers:,}"
)

c3.metric(
    "Overall Churn Rate",
    f"{overall_churn_rate:.2f}%"
)

st.divider()


# =====================================
# FILTER SECTION
# =====================================

st.subheader("Factor Analysis")

factor_options = sorted(
    factors["Factor"].unique().tolist()
)

selected_factor = st.selectbox(
    "Select Customer Factor",
    factor_options
)

filtered = factors[
    factors["Factor"] == selected_factor
].sort_values(
    "Churn_Rate",
    ascending=False
).copy()


if filtered.empty:

    st.warning("No data available for this factor.")

    st.stop()


# =====================================
# FACTOR KPI SECTION
# =====================================

highest_category = filtered.iloc[0]

lowest_category = filtered.iloc[-1]

highest_rate = highest_category["Churn_Rate"]

lowest_rate = lowest_category["Churn_Rate"]

rate_difference = highest_rate - lowest_rate

analyzed_customers = filtered["Customers"].sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Categories",
    f"{len(filtered)}"
)

col2.metric(
    "Customers Analyzed",
    f"{analyzed_customers:,.0f}"
)

col3.metric(
    "Highest Churn Rate",
    f"{highest_rate:.2f}%",
    help=f"Category: {highest_category['Category']}"
)

col4.metric(
    "Churn Rate Gap",
    f"{rate_difference:.2f} percentage points"
)

st.divider()


# =====================================
# CHURN RATE CHART
# =====================================

st.subheader(
    f"Churn Rate by {selected_factor}"
)

fig = px.bar(
    filtered.sort_values(
        "Churn_Rate",
        ascending=True
    ),
    x="Churn_Rate",
    y="Category",
    orientation="h",
    text="Churn_Rate",
    title=f"Historical Churn Rate by {selected_factor}",
    labels={
        "Churn_Rate": "Churn Rate (%)",
        "Category": selected_factor
    },
    hover_data=[
        "Customers",
        "Churned"
    ]
)

fig.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    xaxis=dict(
        range=[
            0,
            min(
                110,
                max(10, highest_rate * 1.2)
            )
        ],
        title="Churn Rate (%)"
    ),
    yaxis_title=selected_factor
)

st.plotly_chart(
    style_chart(fig),
    use_container_width=True
)


# =====================================
# CUSTOMER DISTRIBUTION
# =====================================

st.subheader("Customer Distribution")

col1, col2 = st.columns(2)

with col1:

    customer_fig = px.bar(
        filtered,
        x="Category",
        y="Customers",
        text="Customers",
        title="Customers by Category",
        labels={
            "Customers": "Number of Customers",
            "Category": selected_factor
        }
    )

    customer_fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        style_chart(customer_fig),
        use_container_width=True
    )


with col2:

    distribution_fig = px.pie(
        filtered,
        names="Category",
        values="Customers",
        hole=0.55,
        title="Customer Share by Category"
    )

    distribution_fig.update_traces(
        textinfo="percent+label"
    )

    st.plotly_chart(
        style_chart(distribution_fig),
        use_container_width=True
    )


st.divider()


# =====================================
# DETAILED ANALYSIS
# =====================================

st.subheader("Detailed Factor Analysis")

display_df = filtered[
    [
        "Category",
        "Customers",
        "Churned",
        "Churn_Rate"
    ]
].copy()

display_df["Retained"] = (
    display_df["Customers"] - display_df["Churned"]
)

display_df = display_df[
    [
        "Category",
        "Customers",
        "Churned",
        "Retained",
        "Churn_Rate"
    ]
]

st.dataframe(
    display_df.style.format({
        "Customers": "{:,.0f}",
        "Churned": "{:,.0f}",
        "Retained": "{:,.0f}",
        "Churn_Rate": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)


# =====================================
# BUSINESS INSIGHTS
# =====================================

st.divider()

st.subheader("💡 Business Insights")

st.markdown(
    f"""
    **Selected Factor:** {selected_factor}

    - Highest churn category: **{highest_category['Category']}**
      with a churn rate of **{highest_rate:.2f}%**.

    - Lowest churn category: **{lowest_category['Category']}**
      with a churn rate of **{lowest_rate:.2f}%**.

    - Difference between the highest and lowest category:
      **{rate_difference:.2f} percentage points**.

    - Total customers included in this factor analysis:
      **{analyzed_customers:,.0f}**.
    """
)

if highest_rate > overall_churn_rate:

    st.warning(
        "The highest-churn category has a churn rate "
        "above the overall dataset churn rate. "
        "It may deserve further investigation."
    )

else:

    st.info(
        "The highest-churn category is not above "
        "the overall dataset churn rate."
    )


# =====================================
# DOWNLOAD SECTION
# =====================================

st.divider()

st.subheader("Export Analysis")

csv_data = filtered.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Factor Analysis CSV",
    data=csv_data,
    file_name=f"ChurnWatch_{selected_factor.replace(' ', '_')}.csv",
    mime="text/csv",
    use_container_width=True
)


# =====================================
# INTERPRETATION NOTE
# =====================================

st.info(
    "Interpretation: These charts show descriptive "
    "relationships between customer attributes and "
    "historical churn. They do not establish causation "
    "or represent machine-learning feature importance."
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Intelligence | "
    "Python • Streamlit • Pandas • Plotly • MySQL"
)
