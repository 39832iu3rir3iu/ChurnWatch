
import streamlit as st
import plotly.express as px

from src.data_loader import load_data
from src.churn_factors import calculate_churn_factors

st.set_page_config(
    page_title="Churn Factors | ChurnWatch",
    page_icon="📈",
    layout="wide"
)

st.title("Customer Churn Factors")
st.caption("Explore customer attributes associated with churn.")

try:
    df = load_data(source="mysql")
    factors = calculate_churn_factors(df)

except Exception as e:
    st.error(f"Unable to load analysis: {e}")
    st.stop()

if factors.empty:
    st.warning("No factor data available.")
    st.stop()

selected_factor = st.selectbox(
    "Select Customer Factor",
    factors["Factor"].unique()
)

filtered = factors[
    factors["Factor"] == selected_factor
].sort_values("Churn_Rate", ascending=False)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Highest Category Churn Rate",
        f"{filtered['Churn_Rate'].max():.2f}%"
    )

with col2:
    st.metric(
        "Total Customers Analyzed",
        f"{filtered['Customers'].sum():,}"
    )

fig = px.bar(
    filtered,
    x="Category",
    y="Churn_Rate",
    text="Churn_Rate",
    title=f"Churn Rate by {selected_factor}",
    labels={
        "Churn_Rate": "Churn Rate (%)",
        "Category": selected_factor
    }
)

fig.update_traces(texttemplate="%{text:.1f}%")
fig.update_layout(yaxis_range=[0, 100])

st.plotly_chart(fig, use_container_width=True)

st.subheader("Detailed Factor Analysis")

st.dataframe(
    filtered[
        ["Category", "Customers", "Churned", "Churn_Rate"]
    ].style.format({"Churn_Rate": "{:.2f}%"}),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Analysis CSV",
    data=filtered.to_csv(index=False),
    file_name="churn_factor_analysis.csv",
    mime="text/csv"
)

st.caption(
    "These are descriptive churn-rate comparisons, not causal "
    "effects or machine-learning feature importance."
)
