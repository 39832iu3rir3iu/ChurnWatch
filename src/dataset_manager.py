
import hashlib
import re

import pandas as pd
import streamlit as st

from src.data_loader import load_uploaded_data


# ==================================================
# CONFIGURATION
# ==================================================

NO_MAPPING = "— Not mapped —"
NO_TARGET = "— No churn target —"
CHOOSE_POSITIVE = "— Select positive label —"

INTERNAL_COLUMNS = ["_churn_flag", "_churn_status"]

COLUMN_ALIASES = {
    "target": [
        "churn", "churned", "ischurned",
        "attrition", "dropout", "exited",
        "cancelled", "canceled", "left",
        "status", "customerstatus", "studentstatus"
    ],
    "id": [
        "customerid", "clientid", "userid",
        "studentid", "memberid", "accountid",
        "subscriberid", "id", "customerkey"
    ],
    "category": [
        "contract", "program", "department",
        "category", "segment", "plan",
        "subscriptiontype", "productcategory",
        "membershiptype", "service"
    ],
    "duration": [
        "tenure", "duration", "monthsactive",
        "subscriptionmonths", "studyyear",
        "yearsactive", "membershipduration",
        "servicelength"
    ],
    "financial": [
        "monthlycharges", "revenue", "totalrevenue",
        "totalcharges", "totalspending",
        "amountspent", "paymentamount",
        "monthlyrevenue", "annualrevenue",
        "fees", "totalfees", "amount"
    ]
}


# ==================================================
# NORMALIZATION HELPERS
# ==================================================

def normalize_column_name(column):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(column).strip().lower()
    )


def normalize_label(value):
    if pd.isna(value):
        return None

    return str(value).strip().casefold()


# ==================================================
# SESSION STATE RESET
# ==================================================

def reset_dataset_state():
    """
    Clear dataset-specific information.

    The uploader widget itself is deliberately preserved.
    """

    keys_to_clear = [
        "dataset_config",
        "active_analysis_dataset",
        "active_dataset",
        "active_dataset_key",
        "active_dataset_name",

        "custom_training_result",
        "custom_target_column",
        "custom_positive_label",
        "custom_saved_path",

        "active_model",
        "model_evaluation",
        "prediction_result",
        "manual_prediction_result",

        "saved_predictions",
        "manual_saved_predictions"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)


def reset_model_state():
    """Clear model and prediction state after configuration changes."""

    keys_to_clear = [
        "custom_training_result",
        "custom_saved_path",
        "active_model",
        "model_evaluation",
        "prediction_result",
        "manual_prediction_result",
        "saved_predictions",
        "manual_saved_predictions"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)


# ==================================================
# COLUMN DETECTION
# ==================================================

def detect_column(columns, field, df=None):

    aliases = COLUMN_ALIASES.get(field, [])

    normalized_columns = {
        normalize_column_name(column): column
        for column in columns
    }

    for alias in aliases:

        column = normalized_columns.get(alias)

        if column is None:
            continue

        if field == "target" and df is not None:

            values = {
                normalize_label(value)
                for value in df[column].dropna()
            }

            if len(values) != 2:
                continue

        return column

    return None


def get_binary_columns(df):

    binary_columns = []

    for column in df.columns:

        if column in INTERNAL_COLUMNS:
            continue

        values = {
            normalize_label(value)
            for value in df[column].dropna()
        }

        if len(values) == 2:
            binary_columns.append(column)

    return binary_columns


def get_unique_labels(series):
    """Return unique display labels without case-insensitive duplicates."""

    labels = []
    seen = set()

    for value in series.dropna():

        normalized = normalize_label(value)

        if normalized is None or normalized in seen:
            continue

        seen.add(normalized)
        labels.append(str(value).strip())

    return labels


def detect_positive_label(values):

    positive_candidates = {
        "yes", "1", "1.0", "true",
        "churned", "dropout", "exited",
        "cancelled", "canceled", "left",
        "inactive", "attrited", "terminated"
    }

    for value in values:

        if normalize_label(value) in positive_candidates:
            return value

    return None


# ==================================================
# OPTIONAL COLUMN SELECTOR
# ==================================================

def optional_column_selector(
    label,
    field,
    columns,
    dataset_key,
    df
):

    detected_column = detect_column(
        columns,
        field,
        df
    )

    options = [NO_MAPPING] + list(columns)

    default_index = (
        options.index(detected_column)
        if detected_column in columns
        else 0
    )

    selected = st.sidebar.selectbox(
        label,
        options,
        index=default_index,
        key=f"{field}_{dataset_key}"
    )

    return None if selected == NO_MAPPING else selected


# ==================================================
# DATASET SELECTOR
# ==================================================

def render_dataset_selector():

    st.sidebar.divider()
    st.sidebar.subheader("📂 Dataset Manager")

    st.sidebar.caption(
        "Upload your company's CSV dataset. "
        "The same active dataset will be used across ChurnWatch pages."
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload Company Dataset (CSV)",
        type=["csv"],
        key="universal_dataset_upload"
    )

    # --------------------------------------------------
    # NO UPLOAD: DO NOT KEEP AN OLD DATASET ACTIVE
    # --------------------------------------------------

    if uploaded_file is None:

        if st.session_state.get("active_dataset_key") is not None:
            reset_dataset_state()

        st.sidebar.info(
            "Upload a CSV dataset to start using ChurnWatch."
        )

        return None, None

    # --------------------------------------------------
    # DATASET IDENTITY
    # --------------------------------------------------

    file_content = uploaded_file.getvalue()

    if not file_content:

        reset_dataset_state()

        st.sidebar.error("The uploaded CSV file is empty.")

        return None, None

    file_hash = hashlib.sha256(file_content).hexdigest()
    dataset_key = f"custom_{file_hash}"

    current_dataset_key = st.session_state.get(
        "active_dataset_key"
    )

    # --------------------------------------------------
    # LOAD NEW DATASET
    # --------------------------------------------------

    if current_dataset_key != dataset_key:

        # Clear the previous dataset before attempting the new load.
        reset_dataset_state()

        try:

            uploaded_file.seek(0)

            df = load_uploaded_data(uploaded_file)

            if df is None or df.empty:
                raise ValueError(
                    "The uploaded dataset contains no usable records."
                )

            if len(df.columns) == 0:
                raise ValueError(
                    "The uploaded dataset has no usable columns."
                )

            if not df.columns.is_unique:
                raise ValueError(
                    "The CSV contains duplicate column names. "
                    "Please make the column names unique."
                )

            st.session_state["active_dataset"] = df.copy()
            st.session_state["active_dataset_key"] = dataset_key
            st.session_state["active_dataset_name"] = uploaded_file.name

        except Exception as error:

            reset_dataset_state()

            st.sidebar.error(
                f"Unable to load uploaded dataset: {error}"
            )

            return None, None

    # --------------------------------------------------
    # GET ACTIVE DATASET
    # --------------------------------------------------

    df = st.session_state.get("active_dataset")

    if df is None or df.empty:

        reset_dataset_state()

        st.sidebar.error(
            "No active dataset is available. Please upload the CSV again."
        )

        return None, None

    df = df.copy()

    dataset_name = st.session_state.get(
        "active_dataset_name",
        uploaded_file.name
    )

    st.sidebar.success(f"Active Dataset: {dataset_name}")

    st.sidebar.caption(
        f"{len(df):,} records | {len(df.columns)} columns"
    )

    columns = list(df.columns)

    # --------------------------------------------------
    # TARGET CONFIGURATION
    # --------------------------------------------------

    st.sidebar.divider()
    st.sidebar.subheader("🎯 Target Configuration")

    binary_columns = get_binary_columns(df)

    detected_target = detect_column(
        columns,
        "target",
        df
    )

    target_options = [NO_TARGET] + binary_columns

    target_index = (
        target_options.index(detected_target)
        if detected_target in binary_columns
        else 0
    )

    selected_target = st.sidebar.selectbox(
        "Target / Outcome Column",
        target_options,
        index=target_index,
        key=f"target_{dataset_key}"
    )

    target_column = (
        None if selected_target == NO_TARGET
        else selected_target
    )

    positive_label = None

    # --------------------------------------------------
    # POSITIVE CLASS CONFIGURATION
    # --------------------------------------------------

    if target_column is not None:

        target_values = get_unique_labels(df[target_column])

        detected_positive = detect_positive_label(target_values)

        positive_options = [CHOOSE_POSITIVE] + target_values

        positive_index = (
            positive_options.index(detected_positive)
            if detected_positive in target_values
            else 0
        )

        selected_positive = st.sidebar.selectbox(
            "Positive Outcome Label",
            positive_options,
            index=positive_index,
            key=(
                f"positive_{dataset_key}_"
                f"{normalize_column_name(target_column)}"
            )
        )

        if selected_positive != CHOOSE_POSITIVE:
            positive_label = selected_positive

        else:
            st.sidebar.warning(
                "Select the positive class to enable churn analysis."
            )

    else:

        st.sidebar.info(
            "No binary target selected. General analytics remain available."
        )

    # --------------------------------------------------
    # OPTIONAL COLUMN MAPPING
    # --------------------------------------------------

    st.sidebar.divider()
    st.sidebar.subheader("🧩 Column Mapping")

    id_column = optional_column_selector(
        "ID Column",
        "id",
        columns,
        dataset_key,
        df
    )

    category_column = optional_column_selector(
        "Category / Segment Column",
        "category",
        columns,
        dataset_key,
        df
    )

    duration_column = optional_column_selector(
        "Duration Column",
        "duration",
        columns,
        dataset_key,
        df
    )

    financial_column = optional_column_selector(
        "Financial / Revenue Column",
        "financial",
        columns,
        dataset_key,
        df
    )

    # --------------------------------------------------
    # NORMALIZED ANALYSIS DATA
    # --------------------------------------------------

    analysis_df = df.copy()

    analysis_df["_churn_flag"] = pd.Series(
        pd.NA,
        index=analysis_df.index,
        dtype="Int64"
    )

    analysis_df["_churn_status"] = pd.Series(
        pd.NA,
        index=analysis_df.index,
        dtype="string"
    )

    has_churn_target = False

    if target_column is not None and positive_label is not None:

        normalized_values = {
            normalize_label(value)
            for value in analysis_df[target_column].dropna()
        }

        normalized_positive = normalize_label(positive_label)

        if (
            len(normalized_values) == 2
            and normalized_positive in normalized_values
        ):

            normalized_target = (
                analysis_df[target_column].map(normalize_label)
            )

            analysis_df["_churn_flag"] = (
                normalized_target == normalized_positive
            ).astype("Int64")

            analysis_df.loc[
                analysis_df[target_column].isna(),
                "_churn_flag"
            ] = pd.NA

            analysis_df["_churn_status"] = (
                analysis_df["_churn_flag"]
                .map({
                    1: "Churned",
                    0: "Retained"
                })
                .astype("string")
            )

            has_churn_target = True

    # --------------------------------------------------
    # CENTRAL DATASET CONFIGURATION
    # --------------------------------------------------

    config = {
        "dataset_name": dataset_name,
        "dataset_key": dataset_key,

        "target_column": target_column,
        "positive_label": positive_label,
        "has_churn_target": has_churn_target,

        "id_column": id_column,
        "category_column": category_column,
        "duration_column": duration_column,
        "financial_column": financial_column
    }

    previous_config = st.session_state.get("dataset_config")

    if previous_config != config:
        reset_model_state()

    st.session_state["dataset_config"] = config
    st.session_state["active_dataset"] = df.copy()
    st.session_state["active_analysis_dataset"] = analysis_df.copy()

    return analysis_df, config


# ==================================================
# GET ACTIVE DATASET
# ==================================================

def get_active_dataset():

    df = st.session_state.get("active_analysis_dataset")
    config = st.session_state.get("dataset_config")

    if df is None or config is None:
        return None, None

    if config.get("dataset_key") != st.session_state.get(
        "active_dataset_key"
    ):
        return None, None

    return df.copy(), config
