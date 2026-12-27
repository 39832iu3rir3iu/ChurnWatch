
import hashlib

import pandas as pd
import streamlit as st

from src.dataset_manager import render_dataset_selector
from src.churn_model import (
    train_custom_churn_model,
    save_custom_best_model
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Custom Dataset | ChurnWatch",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Custom Dataset & Model Training")

st.write(
    "Analyze your company's dataset and train machine learning "
    "models using its configured outcome column."
)


# ==================================================
# LOAD CENTRAL ACTIVE DATASET
# ==================================================

try:
    df, config = render_dataset_selector()

except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()


if df is None or df.empty or config is None:

    st.info(
        "Upload your company CSV from the Dataset Manager "
        "in the sidebar to continue."
    )

    st.stop()


df = df.copy()

dataset_key = config.get("dataset_key")
dataset_name = config.get("dataset_name", "Active Dataset")

target_column = config.get("target_column")
positive_label = config.get("positive_label")
id_column = config.get("id_column")

has_churn_target = config.get("has_churn_target", False)


# ==================================================
# CONFIGURATION IDENTITY
# ==================================================

config_identity = (
    str(dataset_key),
    str(target_column),
    str(positive_label),
    str(id_column)
)

config_hash = hashlib.sha256(
    repr(config_identity).encode("utf-8")
).hexdigest()[:16]

training_result_key = (
    f"custom_training_result_{config_hash}"
)

saved_model_key = (
    f"custom_saved_model_{config_hash}"
)


# ==================================================
# DATASET INFORMATION
# ==================================================

st.subheader("1. Active Dataset")

st.success(f"Currently using: {dataset_name}")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")

col2.metric("Total Columns", f"{len(df.columns):,}")

col3.metric(
    "Missing Values",
    f"{int(df.isna().sum().sum()):,}"
)

col4.metric(
    "Duplicate Records",
    f"{int(df.duplicated().sum()):,}"
)

st.caption(f"Dataset identity: {dataset_key}")


with st.expander("Preview Active Dataset"):

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


with st.expander("Dataset Column Information"):

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [
            str(dtype) for dtype in df.dtypes
        ],
        "Missing Values": [
            int(df[column].isna().sum())
            for column in df.columns
        ],
        "Unique Values": [
            int(df[column].nunique(dropna=True))
            for column in df.columns
        ]
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TARGET CONFIGURATION
# ==================================================

st.divider()
st.subheader("2. Target Configuration")

if not has_churn_target:

    st.warning(
        "A valid binary target has not been configured. "
        "General dataset analytics are available, but "
        "churn model training is disabled."
    )

    st.info(
        "Select a binary target and positive label "
        "from the Dataset Manager sidebar."
    )

    st.stop()


if target_column not in df.columns:

    st.error(
        "The configured target column does not exist "
        "in the active dataset. Please reconfigure it."
    )

    st.stop()


if positive_label is None:

    st.warning(
        "Select a positive outcome label in the Dataset Manager."
    )

    st.stop()


st.write(f"**Dataset:** {dataset_name}")
st.write(f"**Target Column:** {target_column}")
st.write(f"**Positive Label:** {positive_label}")

if id_column:
    st.write(f"**ID Column:** {id_column}")
else:
    st.write("**ID Column:** Not mapped")


# ==================================================
# TARGET VALIDATION
# ==================================================

def normalize_label(value):

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


target_values = {
    normalize_label(value)
    for value in df[target_column].dropna()
}

normalized_positive = normalize_label(positive_label)

if len(target_values) != 2:

    st.error(
        "Model training requires exactly two distinct "
        "non-null target classes."
    )

    st.stop()


if normalized_positive not in target_values:

    st.error(
        "The selected positive label does not match "
        "the target column values."
    )

    st.stop()


valid_target_df = df[
    df[target_column].notna()
].copy()


if valid_target_df.empty:

    st.error(
        "No records with valid target labels are available."
    )

    st.stop()


# ==================================================
# TARGET DISTRIBUTION
# ==================================================

st.subheader("Target Distribution")

target_distribution = (
    valid_target_df[target_column]
    .astype(str)
    .value_counts()
    .rename_axis("Target Class")
    .reset_index(name="Records")
)

st.dataframe(
    target_distribution,
    use_container_width=True,
    hide_index=True
)


positive_count = sum(
    normalize_label(value) == normalized_positive
    for value in valid_target_df[target_column]
)

negative_count = len(valid_target_df) - positive_count

distribution_columns = st.columns(2)

distribution_columns[0].metric(
    "Positive Records",
    f"{positive_count:,}"
)

distribution_columns[1].metric(
    "Negative Records",
    f"{negative_count:,}"
)


if positive_count < 2 or negative_count < 2:

    st.error(
        "At least two records from each target class "
        "are required for model training."
    )

    st.stop()


# ==================================================
# MODEL TRAINING
# ==================================================

st.divider()
st.subheader("3. Train Machine Learning Models")

st.caption(
    "Models will be trained using the currently active "
    "dataset and its selected target configuration."
)


if st.button(
    "🚀 Train Custom Churn Models",
    type="primary",
    use_container_width=True,
    key=f"train_custom_model_{config_hash}"
):

    try:

        with st.spinner(
            "Training models on the active dataset..."
        ):

            training_result = train_custom_churn_model(
                df=df,
                target_column=target_column,
                positive_label=positive_label,
                id_column=id_column
            )

            if not isinstance(training_result, dict):

                raise ValueError(
                    "The training function returned an invalid result."
                )


            results_df = training_result.get("results")

            if (
                not isinstance(results_df, pd.DataFrame)
                or results_df.empty
            ):

                raise ValueError(
                    "No model comparison results were returned."
                )


            if "F1 Score" not in results_df.columns:

                raise ValueError(
                    "Model results do not contain the F1 Score column."
                )


            best_model_name = results_df["F1 Score"].idxmax()

            if best_model_name not in training_result.get("models", {}):

                raise ValueError(
                    "The selected best model is not available."
                )


            training_result["best_model_name"] = best_model_name


            saved_result = save_custom_best_model(
                training_result
            )


            if not isinstance(saved_result, dict):

                raise ValueError(
                    "The model-saving function returned an invalid result."
                )


            model_path = saved_result.get("model_path")

            if not model_path:

                raise ValueError(
                    "The saved model path was not returned."
                )


            st.session_state[training_result_key] = training_result

            st.session_state[saved_model_key] = {
                "model_name": saved_result.get("model_name"),
                "model_path": model_path,
                "dataset_key": saved_result.get("dataset_key")
            }


        st.success(
            "Model training and saving completed successfully."
        )


    except Exception as error:

        st.session_state.pop(training_result_key, None)
        st.session_state.pop(saved_model_key, None)

        st.error(f"Model Training Error: {error}")


# ==================================================
# MODEL RESULTS
# ==================================================

if training_result_key in st.session_state:

    result = st.session_state[training_result_key]

    saved_model = st.session_state.get(
        saved_model_key,
        {}
    )

    st.divider()
    st.header("📊 Model Evaluation Results")

    st.write(f"**Dataset:** {dataset_name}")
    st.write(f"**Target Column:** {target_column}")
    st.write(f"**Positive Label:** {positive_label}")


    # --------------------------------------------------
    # VERIFY RESULT IDENTITY
    # --------------------------------------------------

    if result.get("dataset_key") != saved_model.get("dataset_key"):

        st.warning(
            "The training result and saved model do not have "
            "matching dataset identities."
        )

        st.stop()


    results_df = result.get("results")

    if (
        not isinstance(results_df, pd.DataFrame)
        or results_df.empty
    ):

        st.warning(
            "Model evaluation results are unavailable."
        )

        st.stop()


    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    st.subheader("Model Comparison")

    st.dataframe(
        results_df,
        use_container_width=True
    )


    # --------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------

    best_model_name = result.get("best_model_name")

    if best_model_name not in results_df.index:

        best_model_name = results_df["F1 Score"].idxmax()


    best_metrics = results_df.loc[best_model_name]

    st.success(f"Best Model: {best_model_name}")


    # --------------------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------------------

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    metric_columns = st.columns(5)

    for index, metric_name in enumerate(metric_names):

        if metric_name not in results_df.columns:
            continue

        metric_value = best_metrics[metric_name]

        if pd.notna(metric_value):

            metric_columns[index].metric(
                metric_name,
                f"{float(metric_value):.2f}%"
            )

        else:

            metric_columns[index].metric(
                metric_name,
                "N/A"
            )


    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    st.subheader("Confusion Matrix")

    confusion_matrices = result.get(
        "confusion_matrices",
        {}
    )

    if best_model_name in confusion_matrices:

        confusion_matrix = confusion_matrices[best_model_name]

        cm_df = pd.DataFrame(
            confusion_matrix,
            index=[
                "Actual Negative",
                "Actual Positive"
            ],
            columns=[
                "Predicted Negative",
                "Predicted Positive"
            ]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

    else:

        st.info(
            "Confusion matrix is not available for this model."
        )


    # --------------------------------------------------
    # SAVED MODEL INFORMATION
    # --------------------------------------------------

    st.divider()
    st.subheader("Saved Model Information")

    st.write(f"**Model:** {saved_model.get('model_name', best_model_name)}")

    st.write(f"**Dataset Key:** {dataset_key}")

    st.write(
        f"**Model Dataset Key:** "
        f"{saved_model.get('dataset_key', 'Unavailable')}"
    )

    st.code(
        saved_model.get("model_path", "Model path unavailable"),
        language="text"
    )

    st.caption(
        "This model was trained and saved for the active "
        "dataset and target configuration."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "ChurnWatch | Universal Customer Churn Intelligence Platform"
)
