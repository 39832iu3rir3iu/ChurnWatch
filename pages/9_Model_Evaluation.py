
import streamlit as st
import pandas as pd


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Model Evaluation | ChurnWatch",
    page_icon="📊",
    layout="wide"
)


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
# MODEL STATUS
# =====================================

st.subheader("Model Training Status")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Status",
        "Unavailable"
    )

with col2:
    st.metric(
        "Evaluation Status",
        "Pending"
    )

with col3:
    st.metric(
        "ML Framework",
        "Scikit-learn"
    )


st.warning(
    "**Machine Learning evaluation is temporarily unavailable.** "
    "The Windows Application Control policy is blocking a "
    "Scikit-learn compiled component."
)

st.info(
    "The application can display evaluation results after "
    "the ML environment is approved or repaired and the "
    "models are successfully trained."
)

st.divider()


# =====================================
# EVALUATION METRICS
# =====================================

st.subheader("Evaluation Metrics")

st.write(
    "The following metrics will be used to evaluate "
    "the performance of the churn classification models."
)

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Purpose": [
        "Measures the overall proportion of correct predictions.",
        "Measures how many predicted churn customers actually churned.",
        "Measures how many actual churn customers were correctly identified.",
        "Balances precision and recall into a single score.",
        "Measures the model's ability to distinguish between churn classes."
    ],
    "Status": [
        "Pending",
        "Pending",
        "Pending",
        "Pending",
        "Pending"
    ]
})

st.dataframe(
    metrics,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "No evaluation values are shown because a trained model "
    "and test predictions are not currently available."
)

st.divider()


# =====================================
# CONFUSION MATRIX
# =====================================

st.subheader("Confusion Matrix")

st.write(
    "A confusion matrix will compare actual customer churn "
    "labels against the model's predicted labels."
)

matrix_col1, matrix_col2 = st.columns(2)

with matrix_col1:

    st.markdown("**Expected matrix structure**")

    confusion_matrix_placeholder = pd.DataFrame(
        [
            ["Pending", "Pending"],
            ["Pending", "Pending"]
        ],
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
        confusion_matrix_placeholder,
        use_container_width=True
    )

with matrix_col2:

    st.markdown("**How to interpret it**")

    st.markdown("""
    - **True Negative:** Correctly identified retained customers.
    - **True Positive:** Correctly identified churned customers.
    - **False Positive:** Retained customers incorrectly classified as churn.
    - **False Negative:** Churned customers incorrectly classified as retained.
    """)

    st.caption(
        "The matrix above is a placeholder, not actual model output."
    )

st.divider()


# =====================================
# MODEL COMPARISON
# =====================================

st.subheader("Model Comparison")

st.write(
    "ChurnWatch is planned to compare two classification algorithms."
)

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Model Type": [
        "Linear Classification",
        "Ensemble Classification"
    ],
    "Training Status": [
        "Not Available",
        "Not Available"
    ],
    "Evaluation Status": [
        "Pending",
        "Pending"
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

st.divider()


# =====================================
# EVALUATION WORKFLOW
# =====================================

st.subheader("Model Evaluation Workflow")

workflow = [
    (
        "1. Dataset Preparation",
        "Prepare customer features and churn labels."
    ),
    (
        "2. Train-Test Split",
        "Separate training data from unseen testing data."
    ),
    (
        "3. Model Training",
        "Train Logistic Regression and Random Forest."
    ),
    (
        "4. Model Prediction",
        "Generate predictions on the test dataset."
    ),
    (
        "5. Performance Evaluation",
        "Calculate classification metrics and confusion matrix."
    ),
    (
        "6. Model Comparison",
        "Compare performance and select a suitable model."
    )
]

for title, description in workflow:

    with st.container(border=True):

        st.markdown(f"**{title}**")
        st.write(description)


st.divider()


# =====================================
# ENVIRONMENT INFORMATION
# =====================================

with st.expander("Why is model evaluation unavailable?"):

    st.write(
        "The current Windows environment is blocking a "
        "compiled Scikit-learn component through its "
        "Application Control policy."
    )

    st.markdown("""
    **Required next steps:**

    1. Get the blocked official Scikit-learn component reviewed
       by the system administrator.
    2. Verify that Scikit-learn imports successfully.
    3. Run the model training pipeline.
    4. Generate predictions using the test dataset.
    5. Calculate and display actual evaluation metrics.
    """)

    st.info(
        "Do not disable or bypass Windows security controls "
        "to resolve this issue."
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Model Evaluation | "
    "Python, Pandas, Streamlit and Scikit-learn"
)
