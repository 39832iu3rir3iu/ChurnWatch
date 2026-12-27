
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset
from src.churn_model import (
    train_custom_churn_model,
    save_custom_best_model
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Model Evaluation | ChurnWatch",
    page_icon="📊",
    layout="wide"
)


# =====================================
# LOAD ACTIVE DATASET
# =====================================

st.title("📊 Model Evaluation")

st.caption(
    "Machine learning performance monitoring "
    "and classification evaluation."
)

st.divider()

try:
    df, config = get_active_dataset()

    if df is None or df.empty:
        st.warning("No active dataset available.")
        st.stop()

    if config is None:
        st.warning(
            "Dataset configuration is unavailable. "
            "Please select your dataset again."
        )
        st.stop()

except Exception as error:
    st.error(f"Unable to load active dataset: {error}")
    st.stop()


df = df.copy()

dataset_name = config.get("dataset_name", "Active Dataset")
dataset_key = config.get("dataset_key", "default")

target_column = config.get("target_column")
positive_label = config.get("positive_label")
id_column = config.get("id_column")

st.info(f"Active Dataset: **{dataset_name}**")


# =====================================
# VALIDATE CHURN TARGET
# =====================================

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and positive_label is not None
)

if not has_churn_target:

    st.warning(
        "Model evaluation is unavailable because this dataset "
        "does not have a confirmed binary churn/attrition target "
        "and positive class."
    )

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Records", f"{len(df):,}")
    c2.metric("Columns", f"{len(df.columns):,}")
    c3.metric("Numeric Columns", f"{len(df.select_dtypes(include='number').columns):,}")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.stop()


# =====================================
# TARGET VALIDATION
# =====================================

df = df.dropna(subset=[target_column]).reset_index(drop=True)

target_values = (
    df[target_column]
    .astype(str)
    .str.strip()
)

unique_values = target_values.unique().tolist()

if len(unique_values) != 2:

    st.error(
        "Model evaluation requires exactly two target classes. "
        f"Detected classes: {unique_values}"
    )

    st.stop()


positive_count = int(
    (target_values == str(positive_label).strip()).sum()
)

negative_count = len(df) - positive_count

if positive_count == 0 or negative_count == 0:

    st.error(
        "Both positive and negative target classes must contain "
        "records for model evaluation."
    )

    st.stop()


if min(positive_count, negative_count) < 2:

    st.error(
        "Not enough examples in the minority target class "
        "for a reliable train-test split. Add more labelled records."
    )

    st.stop()


# =====================================
# DATASET METRICS
# =====================================

c1, c2, c3 = st.columns(3)

c1.metric("Dataset Records", f"{len(df):,}")
c2.metric("Positive Class Records", f"{positive_count:,}")
c3.metric(
    "Historical Positive Rate",
    f"{positive_count / len(df) * 100:.2f}%"
)

st.caption(
    f"Target: {target_column} | "
    f"Positive class: {positive_label}"
)

st.divider()


# =====================================
# TRAINING AND EVALUATION
# =====================================

@st.cache_resource(show_spinner=False)
def get_model_evaluation(
    active_dataset_key,
    _active_df,
    active_target,
    active_positive_label,
    active_id_column
):

    training_result = train_custom_churn_model(
        _active_df.copy(),
        target_column=active_target,
        positive_label=active_positive_label,
        id_column=active_id_column
    )

    saved_model = save_custom_best_model(training_result)

    return {
        "result": training_result,
        "saved_model": saved_model,
        "total_records": len(_active_df),
        "dataset_key": active_dataset_key
    }


# =====================================
# LOAD MODEL RESULTS
# =====================================

st.subheader("Model Training Status")

try:

    with st.spinner(
        f"Training models for {dataset_name}..."
    ):

        evaluation = get_model_evaluation(
            dataset_key,
            df,
            target_column,
            positive_label,
            id_column
        )

    result = evaluation["result"]
    saved_model = evaluation["saved_model"]

    results = result["results"]

    if results is None or results.empty:
        st.error("No evaluation metrics were generated.")
        st.stop()

    required_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    missing_metrics = [
        metric for metric in required_metrics
        if metric not in results.columns
    ]

    if missing_metrics:
        st.error(
            f"Evaluation results are missing metrics: {missing_metrics}"
        )
        st.stop()

    st.success(
        f"Model evaluation completed for {dataset_name}."
    )

except Exception as error:

    st.error("Model evaluation could not be completed.")
    st.exception(error)

    st.info(
        "Check target labels, available features, dataset size "
        "and model training errors."
    )

    st.stop()


# =====================================
# BEST MODEL
# =====================================

best_model_name = saved_model["model_name"]

if best_model_name not in results.index:

    st.error(
        "The selected model is not present in the evaluation results."
    )
    st.stop()


best_accuracy = float(
    results.loc[best_model_name, "Accuracy"]
)

best_f1 = float(
    results.loc[best_model_name, "F1 Score"]
)

st.subheader("Best Performing Model")

col1, col2, col3 = st.columns(3)

col1.metric("Selected Model", best_model_name)
col2.metric("Best Model Accuracy", f"{best_accuracy:.2f}%")
col3.metric("Best Model F1 Score", f"{best_f1:.2f}%")

st.success(
    f"{best_model_name} selected based on the highest F1 Score."
)

st.caption(
    f"Dataset: {dataset_name} | "
    f"Saved model location: {saved_model.get('model_path', 'Managed by model module')}"
)

st.divider()


# =====================================
# EVALUATION METRICS
# =====================================

st.subheader("Model Performance Metrics")

st.write(
    "Performance comparison using the test dataset."
)

display_results = results.copy()

for metric in required_metrics:
    display_results[metric] = pd.to_numeric(
        display_results[metric],
        errors="coerce"
    ).round(2)

st.dataframe(
    display_results,
    use_container_width=True
)

st.caption(
    "All metric values are percentages."
)

st.divider()


# =====================================
# MODEL COMPARISON CHART
# =====================================

st.subheader("Model Performance Comparison")

chart_metrics = display_results[required_metrics]

fig = px.bar(
    chart_metrics.reset_index(names="Model"),
    x="Model",
    y=required_metrics,
    barmode="group",
    title="Comparison of Classification Metrics",
    labels={
        "value": "Score (%)",
        "variable": "Metric"
    }
)

fig.update_layout(
    template="plotly_white",
    height=420,
    margin=dict(l=20, r=20, t=60, b=20)
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()


# =====================================
# CONFUSION MATRICES
# =====================================

st.subheader("Confusion Matrix")

st.write(
    "The confusion matrix compares actual target classes "
    "with the model's predicted classes."
)

confusion_matrices = result.get("confusion_matrices", {})

model_names = list(confusion_matrices.keys())

if not model_names:

    st.info("Confusion matrices are not available.")

else:

    matrix_columns = st.columns(
        min(2, len(model_names))
    )

    for index, current_model in enumerate(model_names):

        with matrix_columns[index % len(matrix_columns)]:

            st.markdown(f"**{current_model}**")

            matrix = confusion_matrices[current_model]

            matrix = pd.DataFrame(matrix)

            if matrix.shape != (2, 2):

                st.warning(
                    "This model did not return a 2×2 confusion matrix."
                )

                continue

            matrix.index = [
                "Actual: Negative",
                "Actual: Positive"
            ]

            matrix.columns = [
                "Predicted: Negative",
                "Predicted: Positive"
            ]

            st.dataframe(
                matrix,
                use_container_width=True
            )

            tn = int(matrix.iloc[0, 0])
            fp = int(matrix.iloc[0, 1])
            fn = int(matrix.iloc[1, 0])
            tp = int(matrix.iloc[1, 1])

            st.write(f"True Negative: {tn}")
            st.write(f"False Positive: {fp}")
            st.write(f"False Negative: {fn}")
            st.write(f"True Positive: {tp}")

st.divider()


# =====================================
# BUSINESS INTERPRETATION
# =====================================

st.subheader("Business Interpretation")

recall_values = pd.to_numeric(
    results["Recall"],
    errors="coerce"
)

f1_values = pd.to_numeric(
    results["F1 Score"],
    errors="coerce"
)

best_recall_model = recall_values.idxmax()
best_f1_model = f1_values.idxmax()

st.info(
    f"**Highest Recall:** {best_recall_model}. "
    "This model identified the highest proportion of actual "
    "positive-class records in the evaluation."
)

st.info(
    f"**Highest F1 Score:** {best_f1_model}. "
    "This model achieved the strongest balance between "
    "precision and recall."
)

st.warning(
    "These results are based on the model's train-test evaluation. "
    "Performance on genuinely new data may differ. "
    "A single split does not guarantee generalisation."
)

st.divider()


# =====================================
# EVALUATION WORKFLOW
# =====================================

st.subheader("Model Evaluation Workflow")

workflow = [
    (
        "1. Dataset Selection",
        "The currently active dataset is selected."
    ),
    (
        "2. Target Validation",
        "The configured binary target and positive class are validated."
    ),
    (
        "3. Feature Preparation",
        "The target and configured ID column are excluded from features."
    ),
    (
        "4. Train-Test Split",
        "The model module separates data for training and evaluation."
    ),
    (
        "5. Model Training",
        "The available classification models are trained."
    ),
    (
        "6. Model Evaluation",
        "Accuracy, precision, recall, F1 Score and ROC-AUC are calculated."
    ),
    (
        "7. Model Selection",
        "The model with the highest F1 Score is selected."
    ),
    (
        "8. Model Saving",
        "The selected custom model is saved through the model module."
    )
]

for title, description in workflow:

    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(description)


# =====================================
# MODEL INFORMATION
# =====================================

with st.expander("Model and Evaluation Details"):

    st.write("**Active dataset:**", dataset_name)
    st.write("**Target column:**", target_column)
    st.write("**Positive class:**", positive_label)
    st.write("**Selected model:**", best_model_name)

    st.markdown("""
    **Evaluation metrics:**

    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC

    **Important notes:**

    - The target and ID fields are excluded from model features.
    - Preprocessing and model implementation are managed by the model module.
    - The highest F1 Score determines the selected model.
    - Evaluation metrics are not a guarantee of future performance.
    """)

    st.write(
        "Saved model:",
        saved_model.get("model_path", "Managed by model module")
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Dataset-Aware Model Evaluation | "
    "Python, Pandas, Streamlit and Plotly"
)
