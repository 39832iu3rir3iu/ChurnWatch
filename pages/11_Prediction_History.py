
import streamlit as st
import pandas as pd
import plotly.express as px

from src.database import load_prediction_history
from src.dataset_manager import get_active_dataset


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Prediction History | ChurnWatch",
    page_icon="📋",
    layout="wide"
)

st.title("📋 Prediction History")

st.caption(
    "Track, review and analyze predictions generated "
    "from your currently selected dataset."
)

st.divider()


# =====================================
# GET ACTIVE DATASET
# =====================================

try:

    active_df, config = get_active_dataset()

except Exception as error:

    st.error(
        f"Unable to load the active dataset: {error}"
    )

    st.stop()


if active_df is None or active_df.empty:

    st.warning(
        "No active dataset selected. "
        "Please select a dataset from the sidebar first."
    )

    st.stop()


if not config:

    st.warning(
        "Dataset configuration is unavailable. "
        "Please select your dataset again."
    )

    st.stop()


dataset_key = config.get("dataset_key")
dataset_name = config.get(
    "dataset_name",
    "Selected Dataset"
)


if not dataset_key:

    st.error(
        "Dataset identity is missing. "
        "Prediction history cannot be safely separated."
    )

    st.stop()


# =====================================
# ACTIVE DATASET INFORMATION
# =====================================

st.subheader("Currently Selected Dataset")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Dataset",
        str(dataset_name)
    )

with col2:

    st.metric(
        "Dataset Records",
        f"{len(active_df):,}"
    )

st.caption(
    "Only prediction records associated with this dataset "
    "will appear below."
)

st.divider()


# =====================================
# LOAD DATASET-SPECIFIC HISTORY
# =====================================

col_refresh, col_info = st.columns([1, 4])

with col_refresh:

    refresh_clicked = st.button(
        "🔄 Refresh History",
        use_container_width=True
    )

if refresh_clicked:
    st.rerun()


try:

    df = load_prediction_history(
        dataset_key=dataset_key
    )

except Exception as error:

    st.error(
        f"Unable to load prediction history: {error}"
    )

    st.info(
        "Check your MySQL connection and ensure the "
        "predictions table contains the dataset_key column."
    )

    st.stop()


if df is None or df.empty:

    st.info(
        f"No prediction records found for '{dataset_name}'. "
        "Generate and save predictions from the Churn Prediction page."
    )

    st.stop()


with col_info:

    st.caption(
        f"Loaded {len(df):,} prediction records for this dataset."
    )


# =====================================
# DATA PREPARATION
# =====================================

df = df.copy()

required_columns = [
    "prediction_id",
    "customer_id",
    "churn_probability",
    "risk_category",
    "model_name",
    "prediction_type",
    "prediction_date"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Prediction history is missing columns: {missing_columns}"
    )

    st.stop()


df["churn_probability"] = pd.to_numeric(
    df["churn_probability"],
    errors="coerce"
)

df["prediction_date"] = pd.to_datetime(
    df["prediction_date"],
    errors="coerce"
)

df["risk_category"] = (
    df["risk_category"]
    .fillna("Unknown")
    .astype(str)
)

df["prediction_type"] = (
    df["prediction_type"]
    .fillna("Unknown")
    .astype(str)
)

df["customer_id"] = (
    df["customer_id"]
    .fillna("Manual / Not Linked")
    .astype(str)
)

df["model_name"] = (
    df["model_name"]
    .fillna("Unknown")
    .astype(str)
)

# Database stores probability as a value between 0 and 1.
# Display it as a percentage.

df["churn_probability_percent"] = (
    df["churn_probability"] * 100
)


# =====================================
# SUMMARY METRICS
# =====================================

total_predictions = len(df)

existing_predictions = (
    df["prediction_type"]
    .str.contains(
        "existing",
        case=False,
        na=False
    )
    .sum()
)

manual_predictions = (
    df["prediction_type"]
    .str.contains(
        "manual",
        case=False,
        na=False
    )
    .sum()
)

high_risk_predictions = (
    df["risk_category"]
    .str.contains(
        "high",
        case=False,
        na=False
    )
    .sum()
)

st.subheader("Prediction Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Predictions",
    f"{total_predictions:,}"
)

c2.metric(
    "Existing Customer",
    int(existing_predictions)
)

c3.metric(
    "Manual Predictions",
    int(manual_predictions)
)

c4.metric(
    "High Risk Predictions",
    int(high_risk_predictions)
)

st.divider()


# =====================================
# FILTERS
# =====================================

st.subheader("Filter Prediction Records")

f1, f2 = st.columns(2)

with f1:

    prediction_types = [
        "All"
    ] + sorted(
        df["prediction_type"].unique().tolist()
    )

    selected_type = st.selectbox(
        "Prediction Type",
        prediction_types
    )

with f2:

    risk_categories = [
        "All"
    ] + sorted(
        df["risk_category"].unique().tolist()
    )

    selected_risk = st.selectbox(
        "Risk Category",
        risk_categories
    )


filtered_df = df.copy()

if selected_type != "All":

    filtered_df = filtered_df[
        filtered_df["prediction_type"] == selected_type
    ]

if selected_risk != "All":

    filtered_df = filtered_df[
        filtered_df["risk_category"] == selected_risk
    ]


# =====================================
# DATE FILTER
# =====================================

valid_dates = (
    filtered_df["prediction_date"]
    .dropna()
)

if not valid_dates.empty:

    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

    date_range = st.date_input(
        "Prediction Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if (
        isinstance(date_range, (tuple, list))
        and len(date_range) == 2
    ):

        start_date, end_date = date_range

        filtered_df = filtered_df[
            filtered_df["prediction_date"].dt.date.between(
                start_date,
                end_date
            )
        ]

st.caption(
    f"Showing {len(filtered_df):,} matching records."
)

st.divider()


# =====================================
# PREDICTION HISTORY TABLE
# =====================================

st.subheader("Saved Predictions")

if not filtered_df.empty:

    display_columns = [
        "prediction_id",
        "customer_id",
        "churn_probability_percent",
        "risk_category",
        "model_name",
        "prediction_type",
        "prediction_date"
    ]

    display_df = filtered_df[
        display_columns
    ].copy()

    display_df = display_df.rename(
        columns={
            "prediction_id": "Prediction ID",
            "customer_id": "Customer ID",
            "churn_probability_percent": "Churn Probability (%)",
            "risk_category": "Risk Category",
            "model_name": "Model",
            "prediction_type": "Prediction Type",
            "prediction_date": "Prediction Date"
        }
    )

    display_df = display_df.sort_values(
        "Prediction Date",
        ascending=False
    )

    display_df["Churn Probability (%)"] = (
        display_df["Churn Probability (%)"].round(2)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # =====================================
    # CSV DOWNLOAD
    # =====================================

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction History CSV",
        data=csv_data,
        file_name=(
            f"ChurnWatch_History_{dataset_key}.csv"
        ),
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "No records match the selected filters."
    )


st.divider()


# =====================================
# RISK DISTRIBUTION
# =====================================

st.subheader("Risk Category Distribution")

if not filtered_df.empty:

    risk_counts = (
        filtered_df["risk_category"]
        .value_counts()
        .rename_axis("Risk Category")
        .reset_index(
            name="Number of Predictions"
        )
    )

    fig = px.bar(
        risk_counts,
        x="Risk Category",
        y="Number of Predictions",
        color="Risk Category",
        title="Predictions by Risk Category",
        text="Number of Predictions"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Risk Category",
        yaxis_title="Number of Predictions"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:

    st.info(
        "No records available for the selected filters."
    )


st.divider()


# =====================================
# MODEL DISTRIBUTION
# =====================================

st.subheader("Model Usage Distribution")

if not filtered_df.empty:

    model_counts = (
        filtered_df["model_name"]
        .value_counts()
        .rename_axis("Model")
        .reset_index(
            name="Number of Predictions"
        )
    )

    model_fig = px.pie(
        model_counts,
        names="Model",
        values="Number of Predictions",
        title="Predictions Generated by Each Model",
        hole=0.45
    )

    st.plotly_chart(
        model_fig,
        use_container_width=True
    )

else:

    st.info(
        "No model usage data available."
    )


st.divider()


# =====================================
# FOOTER
# =====================================

st.caption(
    f"ChurnWatch | Prediction History | {dataset_name}"
)
