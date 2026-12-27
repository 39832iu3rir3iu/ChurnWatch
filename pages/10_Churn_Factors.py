
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset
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
        margin=dict(
            l=20,
            r=20,
            t=65,
            b=20
        ),
        title_font_size=18,
        legend_title_text=""
    )

    return fig


# =====================================
# LOAD ACTIVE DATASET
# =====================================

try:

    df, config = get_active_dataset()

except Exception as error:

    st.error(
        f"Unable to load active dataset: {error}"
    )

    st.stop()


if df is None or df.empty:

    st.warning(
        "No active dataset is available. "
        "Select a dataset from the sidebar."
    )

    st.stop()


if not config:

    st.warning(
        "Dataset configuration is unavailable."
    )

    st.stop()


df = df.copy().reset_index(drop=True)

dataset_name = config.get(
    "dataset_name",
    "Active Dataset"
)

dataset_key = config.get("dataset_key")

target_column = config.get("target_column")

positive_label = config.get("positive_label")

id_column = config.get("id_column")


# =====================================
# HEADER
# =====================================

st.title("📈 Customer Churn Factors")

st.caption(
    "Discover customer characteristics associated "
    "with higher historical positive-target rates."
)

st.info(
    f"Active Dataset: **{dataset_name}**"
)

st.divider()


# =====================================
# TARGET VALIDATION
# =====================================

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and positive_label is not None
)

if not has_churn_target:

    st.warning(
        "Factor analysis is unavailable because this dataset "
        "does not have a confirmed binary churn, attrition "
        "or dropout target."
    )

    st.subheader("Active Dataset Overview")

    st.metric(
        "Total Records",
        f"{len(df):,}"
    )

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.caption(
        "Select a valid binary target and confirm its positive "
        "class in the Custom Dataset page to enable this analysis."
    )

    st.stop()


df = df.dropna(
    subset=[target_column]
).reset_index(drop=True)


if df.empty:

    st.warning(
        "No labelled records are available."
    )

    st.stop()


# =====================================
# VERIFY TARGET CLASSES
# =====================================

def normalize_label(value):

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


positive_normalized = normalize_label(
    positive_label
)

normalized_target = df[target_column].map(
    normalize_label
)

target_classes = (
    normalized_target.dropna().unique().tolist()
)

if len(target_classes) != 2:

    st.error(
        "Factor analysis requires exactly two target classes. "
        f"Detected classes: {target_classes}"
    )

    st.stop()


if positive_normalized not in target_classes:

    st.error(
        "Configured positive class does not match "
        "the active dataset target values."
    )

    st.stop()


positive_mask = (
    normalized_target == positive_normalized
)

positive_count = int(
    positive_mask.sum()
)

negative_count = len(df) - positive_count

if positive_count == 0 or negative_count == 0:

    st.error(
        "Both positive and negative target classes "
        "must be present."
    )

    st.stop()


overall_positive_rate = (
    positive_count / len(df)
) * 100


# =====================================
# DETECT ANALYSIS COLUMNS
# =====================================

excluded_columns = {
    target_column,
    "_churn_flag",
    "_churn_status"
}

if id_column:
    excluded_columns.add(id_column)


categorical_columns = [
    column
    for column in df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns
    if column not in excluded_columns
]


# Include numeric columns with a small number of distinct values.
# Examples: customer age group, account type code, binary indicators.

for column in df.select_dtypes(
    include=["number"]
).columns:

    if column in excluded_columns:
        continue

    unique_count = df[column].nunique(dropna=True)

    if 2 <= unique_count <= 15:
        categorical_columns.append(column)


categorical_columns = list(
    dict.fromkeys(categorical_columns)
)


if not categorical_columns:

    st.warning(
        "No suitable categorical or low-cardinality columns "
        "were found for factor analysis."
    )

    st.info(
        "General analytics are still available. "
        "Factor analysis needs columns containing meaningful groups."
    )

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.stop()


# =====================================
# BUILD FACTOR DATA
# =====================================

try:

    factors = calculate_churn_factors(
        df=df,
        target_column=target_column,
        positive_label=positive_label,
        categorical_columns=categorical_columns
    )

except Exception as error:

    st.error(
        f"Unable to calculate factor analysis: {error}"
    )

    st.stop()


if factors is None or factors.empty:

    st.warning(
        "No valid factor analysis records were generated."
    )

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
    column
    for column in required_columns
    if column not in factors.columns
]

if missing_columns:

    st.error(
        f"Missing columns in factor analysis: {missing_columns}"
    )

    st.stop()


factors = factors.copy()

for column in [
    "Customers",
    "Churned",
    "Churn_Rate"
]:

    factors[column] = pd.to_numeric(
        factors[column],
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

    st.warning(
        "No valid factor records are available."
    )

    st.stop()


# =====================================
# HEADER KPIs
# =====================================

st.subheader("Overall Dataset Analysis")

total_records = len(df)

total_factors = factors["Factor"].nunique()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Records",
    f"{total_records:,}"
)

c2.metric(
    "Positive Target Records",
    f"{positive_count:,}"
)

c3.metric(
    "Overall Positive Rate",
    f"{overall_positive_rate:.2f}%"
)

c4.metric(
    "Analyzed Factors",
    f"{total_factors:,}"
)

st.caption(
    f"Target column: {target_column} | "
    f"Positive class: {positive_label}"
)

st.divider()


# =====================================
# FACTOR SELECTION
# =====================================

st.subheader("Factor Analysis")

factor_options = sorted(
    factors["Factor"].unique().tolist()
)

selected_factor = st.selectbox(
    "Select Customer Factor",
    factor_options,
    key=f"factor_selector_{dataset_key}"
)


filtered = factors[
    factors["Factor"] == selected_factor
].sort_values(
    "Churn_Rate",
    ascending=False
).copy()


if filtered.empty:

    st.warning(
        "No data available for this factor."
    )

    st.stop()


# =====================================
# FACTOR KPIs
# =====================================

highest_category = filtered.iloc[0]

lowest_category = filtered.iloc[-1]

highest_rate = float(
    highest_category["Churn_Rate"]
)

lowest_rate = float(
    lowest_category["Churn_Rate"]
)

rate_difference = (
    highest_rate - lowest_rate
)

analyzed_customers = filtered["Customers"].sum()


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Categories",
    f"{len(filtered):,}"
)

col2.metric(
    "Records Analyzed",
    f"{analyzed_customers:,.0f}"
)

col3.metric(
    "Highest Positive Rate",
    f"{highest_rate:.2f}%",
    help=f"Category: {highest_category['Category']}"
)

col4.metric(
    "Rate Difference",
    f"{rate_difference:.2f} percentage points"
)

st.divider()


# =====================================
# POSITIVE RATE CHART
# =====================================

st.subheader(
    f"Positive Target Rate by {selected_factor}"
)

chart_data = filtered.sort_values(
    "Churn_Rate",
    ascending=True
)

fig = px.bar(
    chart_data,
    x="Churn_Rate",
    y="Category",
    orientation="h",
    text="Churn_Rate",
    title=f"Historical Positive Rate by {selected_factor}",
    labels={
        "Churn_Rate": "Positive Target Rate (%)",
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
        title="Positive Target Rate (%)"
    ),
    yaxis_title=selected_factor
)

st.plotly_chart(
    style_chart(fig),
    use_container_width=True
)


# =====================================
# CATEGORY DISTRIBUTION
# =====================================

st.subheader(
    "Record Distribution"
)

col1, col2 = st.columns(2)

with col1:

    customer_fig = px.bar(
        filtered.sort_values(
            "Customers",
            ascending=False
        ),
        x="Category",
        y="Customers",
        text="Customers",
        title="Records by Category",
        labels={
            "Customers": "Number of Records",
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
        title="Record Share by Category"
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
# DETAILED FACTOR ANALYSIS
# =====================================

st.subheader(
    "Detailed Factor Analysis"
)

display_df = filtered[
    [
        "Category",
        "Customers",
        "Churned",
        "Churn_Rate"
    ]
].copy()

display_df["Retained"] = (
    display_df["Customers"]
    - display_df["Churned"]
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

display_df = display_df.rename(
    columns={
        "Churned": "Positive Target Records",
        "Retained": "Negative Target Records",
        "Churn_Rate": "Positive Target Rate (%)"
    }
)

st.dataframe(
    display_df.style.format({
        "Customers": "{:,.0f}",
        "Positive Target Records": "{:,.0f}",
        "Negative Target Records": "{:,.0f}",
        "Positive Target Rate (%)": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)


# =====================================
# BUSINESS INSIGHTS
# =====================================

st.divider()

st.subheader(
    "💡 Business Insights"
)

st.markdown(
    f"""
    **Selected Factor:** {selected_factor}

    - Highest positive-target category: **{highest_category['Category']}**
      with a rate of **{highest_rate:.2f}%**.

    - Lowest positive-target category: **{lowest_category['Category']}**
      with a rate of **{lowest_rate:.2f}%**.

    - Difference between the highest and lowest category:
      **{rate_difference:.2f} percentage points**.

    - Total records included in this factor analysis:
      **{analyzed_customers:,.0f}**.
    """
)


if highest_rate > overall_positive_rate:

    st.warning(
        "The highest-rate category is above the overall "
        "dataset positive rate. It may deserve further investigation."
    )

else:

    st.info(
        "The highest-rate category is not above "
        "the overall dataset positive rate."
    )


# =====================================
# DOWNLOAD SECTION
# =====================================

st.divider()

st.subheader(
    "Export Analysis"
)

csv_data = filtered.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Factor Analysis CSV",
    data=csv_data,
    file_name=(
        f"ChurnWatch_{selected_factor.replace(' ', '_')}.csv"
    ),
    mime="text/csv",
    use_container_width=True
)


# =====================================
# INTERPRETATION NOTE
# =====================================

st.info(
    "Interpretation: These charts show descriptive relationships "
    "between dataset attributes and the historical positive target "
    "rate. They do not establish causation or represent "
    "machine-learning feature importance."
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    f"ChurnWatch | Factor Analysis | {dataset_name}"
)
