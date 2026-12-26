
import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.churn_model import (
    train_and_compare_models,
    save_best_model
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
# MODEL TRAINING AND CACHING
# =====================================

@st.cache_resource(show_spinner=False)
def get_model_evaluation():

    df = load_data(source="csv")

    result = train_and_compare_models(df)

    saved_model = save_best_model(result)

    return {
        "result": result,
        "saved_model": saved_model,
        "total_records": len(df)
    }


# =====================================
# HEADER
# =====================================

st.title("📊 Model Evaluation")

st.caption(
    "Machine learning performance monitoring "
    "and classification evaluation."
)

st.divider()



# =====================================
# LOAD MODEL RESULTS
# =====================================

st.subheader("Model Training Status")

try:

    with st.spinner(
        "Training Logistic Regression and Decision Tree Ensemble..."
    ):
        evaluation = get_model_evaluation()

    result = evaluation["result"]
    saved_model = evaluation["saved_model"]

    results = result["results"]

    st.success(
        "Both machine learning models trained successfully!"
    )

except Exception as error:

    st.error(
        "Model evaluation could not be completed."
    )

    st.exception(error)

    st.info(
        "Check the dataset, dependencies and terminal error."
    )

    st.stop()



# =====================================
# MODEL STATUS
# =====================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Status",
        "Trained"
    )

with col2:
    st.metric(
        "Evaluation Status",
        "Completed"
    )

with col3:
    st.metric(
        "Dataset Records",
        f"{evaluation['total_records']:,}"
    )

st.divider()


# =====================================
# BEST MODEL
# =====================================

st.subheader("Best Performing Model")

best_model_name = saved_model["model_name"]

best_f1 = results.loc[
    best_model_name, "F1 Score"
]

best_accuracy = results.loc[
    best_model_name, "Accuracy"
]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Selected Model",
        best_model_name
    )

with col2:
    st.metric(
        "Best Model Accuracy",
        f"{best_accuracy}%"
    )

with col3:
    st.metric(
        "Best Model F1 Score",
        f"{best_f1}%"
    )

st.success(
    f"{best_model_name} selected based on the highest F1 Score."
)

st.caption(
    f"Saved model location: {saved_model['model_path']}"
)

st.divider()


# =====================================
# EVALUATION METRICS
# =====================================

st.subheader("Model Performance Metrics")

st.write(
    "Performance comparison using the unseen test dataset."
)

st.dataframe(
    results,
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

chart_metrics = results[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
]

st.bar_chart(
    chart_metrics,
    y_label="Score (%)",
    height=400
)

st.divider()


# =====================================
# CONFUSION MATRIX
# =====================================

st.subheader("Confusion Matrix")

st.write(
    "The confusion matrix shows how correctly each model "
    "identified churn and non-churn customers."
)

matrix_col1, matrix_col2 = st.columns(2)

model_columns = [
    ("Logistic Regression", matrix_col1),
    ("Random Forest", matrix_col2)
]

for model_name, column in model_columns:

    with column:

        st.markdown(f"**{model_name}**")

        matrix = result["confusion_matrices"][model_name]

        matrix_df = pd.DataFrame(
            matrix,
            index=[
                "Actual: No Churn",
                "Actual: Churn"
            ],
            columns=[
                "Predicted: No Churn",
                "Predicted: Churn"
            ]
        )

        st.dataframe(
            matrix_df,
            use_container_width=True
        )

        tn, fp, fn, tp = matrix.ravel()

        st.write(f"True Negative: {tn}")
        st.write(f"False Positive: {fp}")
        st.write(f"False Negative: {fn}")
        st.write(f"True Positive: {tp}")

st.divider()


# =====================================
# BUSINESS INTERPRETATION
# =====================================

st.subheader("Business Interpretation")

logistic_recall = results.loc[
    "Logistic Regression", "Recall"
]

random_forest_recall = results.loc[
    "Random Forest", "Recall"
]

logistic_f1 = results.loc[
    "Logistic Regression", "F1 Score"
]

random_forest_f1 = results.loc[
    "Random Forest", "F1 Score"
]

if logistic_recall > random_forest_recall:

    st.info(
        "Logistic Regression identifies a higher proportion "
        "of actual churn customers in this evaluation."
    )

elif random_forest_recall > logistic_recall:

    st.info(
        "Random Forest identifies a higher proportion "
        "of actual churn customers in this evaluation."
    )

else:

    st.info(
        "Both models have equal recall in this evaluation."
    )


if logistic_f1 > random_forest_f1:

    st.write(
        "Logistic Regression has the higher F1 Score."
    )

elif random_forest_f1 > logistic_f1:

    st.write(
        "Random Forest has the higher F1 Score."
    )

else:

    st.write(
        "Both models have equal F1 Scores."
    )


st.warning(
    "These results are based on a single 80:20 train-test split. "
    "Model performance may vary on new customer data."
)

st.divider()


# =====================================
# EVALUATION WORKFLOW
# =====================================

st.subheader("Model Evaluation Workflow")

workflow = [
    (
        "1. Dataset Preparation",
        "Customer features and churn labels are prepared."
    ),
    (
        "2. Train-Test Split",
        "80% data is used for training and 20% for testing."
    ),
    (
        "3. Data Preprocessing",
        "Missing values, scaling and categorical encoding "
        "are handled through pipelines."
    ),
    (
        "4. Model Training",
        "Logistic Regression and Random Forest are trained."
    ),
    (
        "5. Model Evaluation",
        "Classification metrics and confusion matrices "
        "are calculated."
    ),
    (
        "6. Best Model Selection",
        "The model with the highest F1 Score is selected."
    ),
    (
        "7. Model Saving",
        "The selected model is saved as a Joblib file."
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

    st.markdown("""
    **Algorithms used:**

    - Logistic Regression
    - Random Forest Classifier

    **Evaluation metrics:**

    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC

    **Preprocessing techniques:**

    - Median imputation for numerical columns
    - Most frequent imputation for categorical columns
    - Standard Scaling
    - One-Hot Encoding

    **Model selection:**

    The model with the highest F1 Score is selected
    and saved for future use.
    """)

    st.write(
        "Saved model:",
        saved_model["model_path"]
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Model Evaluation | "
    "Python, Pandas, Streamlit and Scikit-learn"
)
