
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Profile | ChurnWatch",
    page_icon="👤",
    layout="wide"
)


# =====================================
# HELPER FUNCTIONS
# =====================================

def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        title_font_size=17,
        legend_title_text=""
    )

    return fig


def display_value(value):

    if pd.isna(value):
        return "Not Available"

    if isinstance(value, float):
        return f"{value:,.2f}"

    return str(value)


# =====================================
# LOAD ACTIVE DATASET
# =====================================

st.title("👤 Customer Search & Profile")

st.write(
    "Explore individual records, customer attributes, "
    "numeric information and available churn status."
)

try:

    df, config = get_active_dataset()

except Exception as error:

    st.error(f"Unable to load active dataset: {error}")
    st.stop()


if df is None or df.empty:

    st.warning(
        "Please select a dataset from the Home page first."
    )
    st.stop()


if config is None:

    st.error(
        "Dataset configuration is unavailable. "
        "Please reselect your dataset."
    )
    st.stop()


df = df.copy().reset_index(drop=True)

dataset_name = config.get(
    "dataset_name",
    "Active Dataset"
)

dataset_key = config.get(
    "dataset_key",
    "default"
)

id_column = config.get("id_column")
target_column = config.get("target_column")
positive_label = config.get("positive_label")

duration_column = config.get("duration_column")
financial_column = config.get("financial_column")

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column in df.columns
    and "_churn_flag" in df.columns
    and df["_churn_flag"].notna().any()
)

st.caption(f"Active Dataset: {dataset_name}")

st.divider()


# =====================================
# AVAILABLE COLUMN GROUPS
# =====================================

internal_columns = {
    "_churn_flag",
    "_churn_status"
}

profile_columns = [
    column
    for column in df.columns
    if column not in internal_columns
    and not str(column).startswith("_")
]

categorical_columns = [
    column
    for column in df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns
    if column in profile_columns
]

numeric_columns = [
    column
    for column in df.select_dtypes(
        include="number"
    ).columns
    if column in profile_columns
]

# Exclude ID and target from ordinary profile metrics.
numeric_profile_columns = [
    column
    for column in numeric_columns
    if column not in {id_column, target_column}
]

if id_column not in df.columns:
    id_column = None


# =====================================
# CUSTOMER SEARCH
# =====================================

st.subheader("🔎 Find a Customer / Record")

if id_column:

    st.caption(
        f"Records are identified using mapped ID column: {id_column}"
    )

    record_labels = []

    for position in range(len(df)):

        record_id = df.iloc[position][id_column]

        record_labels.append(
            f"Record {position + 1} | {display_value(record_id)}"
        )

else:

    st.info(
        "No ID column is mapped. Records will be identified "
        "using their row numbers."
    )

    record_labels = [
        f"Record {position + 1}"
        for position in range(len(df))
    ]


search_col, info_col = st.columns([2, 1])

with search_col:

    selected_record = st.selectbox(
        "Select Record",
        options=range(len(df)),
        format_func=lambda position: record_labels[position],
        key=f"profile_record_{dataset_key}"
    )

with info_col:

    st.metric(
        "Available Records",
        f"{len(df):,}"
    )


customer = df.iloc[selected_record].copy()

st.divider()


# =====================================
# RECORD OVERVIEW
# =====================================

st.subheader("📊 Record Overview")

overview_columns = []

if id_column:
    overview_columns.append(id_column)

if duration_column in numeric_profile_columns:
    overview_columns.append(duration_column)

if financial_column in numeric_profile_columns:
    overview_columns.append(financial_column)

# Add other numeric fields if mapped fields are unavailable.
for column in numeric_profile_columns:

    if column not in overview_columns:
        overview_columns.append(column)

overview_columns = overview_columns[:4]

if overview_columns:

    metric_columns = st.columns(len(overview_columns))

    for metric_col, column in zip(
        metric_columns,
        overview_columns
    ):

        value = customer[column]

        metric_col.metric(
            column,
            display_value(value)
        )

else:

    st.info(
        "No suitable numeric or ID fields are available for overview metrics."
    )


# =====================================
# CHURN STATUS
# =====================================

st.divider()

st.subheader("Customer Churn Status")

if has_churn_target:

    churn_flag = customer["_churn_flag"]

    if pd.isna(churn_flag):

        st.warning(
            "Churn status is missing for this record."
        )

    elif int(churn_flag) == 1:

        st.error(
            f"Positive Churn Label: {positive_label}"
        )

    else:

        st.success(
            "Negative Churn Label: Record is not marked as churned."
        )

    st.caption(
        f"Status is derived from mapped target column: {target_column}"
    )

else:

    st.info(
        "Churn status is unavailable because this dataset "
        "does not have a confirmed churn/attrition target."
    )


# =====================================
# RECORD INFORMATION
# =====================================

st.divider()

st.subheader("Record Information")

tab1, tab2, tab3 = st.tabs([
    "📋 All Details",
    "🏷️ Categorical Details",
    "🔢 Numeric Details"
])


with tab1:

    details_df = pd.DataFrame({
        "Attribute": profile_columns,
        "Value": [
            display_value(customer[column])
            for column in profile_columns
        ]
    })

    st.dataframe(
        details_df,
        use_container_width=True,
        hide_index=True
    )


with tab2:

    if categorical_columns:

        category_details = pd.DataFrame({
            "Attribute": categorical_columns,
            "Value": [
                display_value(customer[column])
                for column in categorical_columns
            ]
        })

        st.dataframe(
            category_details,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No categorical columns are available."
        )


with tab3:

    if numeric_profile_columns:

        numeric_details = pd.DataFrame({
            "Attribute": numeric_profile_columns,
            "Value": [
                display_value(customer[column])
                for column in numeric_profile_columns
            ]
        })

        st.dataframe(
            numeric_details,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No numeric columns are available."
        )


# =====================================
# CUSTOMER RISK ANALYSIS
# =====================================

st.divider()

st.subheader("⚠️ Individual Risk Assessment")

st.info(
    "This page displays the selected record and its known attributes. "
    "It does not assign an individual risk score using arbitrary rules. "
    "Use the Churn Prediction module for a trained model-based prediction."
)

if not has_churn_target:

    st.caption(
        "Individual churn assessment is unavailable without a confirmed target."
    )

else:

    st.caption(
        "Historical churn status is available, but it is not the same "
        "as a prediction of future churn."
    )


# =====================================
# RETENTION INFORMATION
# =====================================

st.divider()

st.subheader("🎯 Customer Insights")

if has_churn_target:

    if pd.notna(customer["_churn_flag"]):

        if int(customer["_churn_flag"]) == 1:

            st.warning(
                "This record is labelled as churned. "
                "Historical churn status alone cannot establish "
                "the reason for leaving."
            )

        else:

            st.success(
                "This record is labelled as non-churned. "
                "Continue monitoring customer experience using "
                "relevant business indicators."
            )

    else:

        st.info(
            "No confirmed churn label is available for this record."
        )

else:

    st.info(
        "Retention recommendations require a confirmed churn target "
        "and suitable business context. No unsupported recommendation "
        "has been generated."
    )


# =====================================
# NUMERIC ATTRIBUTE ANALYSIS
# =====================================

st.divider()

st.subheader("📈 Numeric Attribute Analysis")

if numeric_profile_columns:

    selected_numeric_column = st.selectbox(
        "Select numeric attribute",
        numeric_profile_columns,
        key=f"profile_numeric_{dataset_key}"
    )

    numeric_series = pd.to_numeric(
        df[selected_numeric_column],
        errors="coerce"
    )

    valid_values = numeric_series.dropna()

    if not valid_values.empty:

        comparison_data = pd.DataFrame({
            "Statistic": [
                "Selected Record",
                "Dataset Average",
                "Dataset Median"
            ],
            "Value": [
                pd.to_numeric(
                    pd.Series([customer[selected_numeric_column]]),
                    errors="coerce"
                ).iloc[0],
                valid_values.mean(),
                valid_values.median()
            ]
        })

        fig = px.bar(
            comparison_data,
            x="Statistic",
            y="Value",
            color="Statistic",
            text_auto=".2f",
            title=f"{selected_numeric_column}: Record vs Dataset"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.caption(
            "This is a descriptive comparison, not a risk or performance score."
        )

    else:

        st.info(
            "No valid numeric values are available in this column."
        )

else:

    st.info(
        "Numeric comparison is unavailable for this dataset."
    )


# =====================================
# CUSTOMER PROFILE EXPORT
# =====================================

st.divider()

st.subheader("📥 Export Record Profile")

export_df = pd.DataFrame({
    "Attribute": profile_columns,
    "Value": [
        display_value(customer[column])
        for column in profile_columns
    ]
})

csv_data = export_df.to_csv(
    index=False
).encode("utf-8-sig")

record_identifier = (
    display_value(customer[id_column])
    if id_column
    else f"record_{selected_record + 1}"
)

safe_identifier = "".join(
    character
    if character.isalnum() or character in ("-", "_")
    else "_"
    for character in record_identifier
)

st.download_button(
    label="Download Record Profile (CSV)",
    data=csv_data,
    file_name=f"{safe_identifier}_profile.csv",
    mime="text/csv",
    key=f"profile_download_{dataset_key}_{selected_record}"
)


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Intelligence | "
    "Python, Pandas, Plotly and Streamlit"
)
