
import streamlit as st
import pandas as pd
import plotly.express as px

from src.dataset_manager import get_active_dataset
from src.churn_model import (
    train_custom_churn_model,
    save_custom_best_model
)
from src.database import (
    save_prediction,
    is_database_configured
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Churn Prediction | ChurnWatch",
    page_icon="🔮",
    layout="wide"
)

DATABASE_ENABLED = is_database_configured()


# =====================================
# SESSION STATE
# =====================================

defaults = {
    "saved_existing_predictions": set(),
    "saved_manual_predictions": set(),
    "manual_prediction_result": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================
# CHART THEME
# =====================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        ),
        title_font_size=17
    )

    return fig


# =====================================
# LABEL NORMALIZATION
# =====================================

def normalize_label(value):

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


# =====================================
# LOAD ACTIVE DATASET
# =====================================

try:

    df, config = get_active_dataset()

    if df is None or df.empty:

        st.warning(
            "No active dataset is available."
        )

        st.stop()

    if config is None:

        st.warning(
            "Dataset configuration is unavailable. "
            "Please select your dataset again from the sidebar."
        )

        st.stop()

except Exception as error:

    st.error(
        f"Unable to load active dataset: {error}"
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


if not dataset_key:

    st.error(
        "Dataset identity is missing. "
        "Please select your dataset again."
    )

    st.stop()


# =====================================
# TARGET AVAILABILITY
# =====================================

has_churn_target = (
    config.get("has_churn_target", False)
    and target_column is not None
    and target_column in df.columns
    and positive_label is not None
)

if has_churn_target:

    df = df.dropna(
        subset=[target_column]
    ).reset_index(drop=True)

    if df.empty:
        has_churn_target = False


# =====================================
# HEADER
# =====================================

st.title("🔮 Customer Churn Prediction")

st.write(
    "Predict the positive-class probability using a model "
    "trained on the currently selected dataset."
)

st.info(
    f"Active Dataset: **{dataset_name}**"
)

st.caption(
    "The model and prediction results are separated by dataset. "
    "Previous IBM demo results are not reused for another dataset."
)

st.divider()


# =====================================
# GENERAL DATASET INFORMATION
# =====================================

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Records",
    f"{len(df):,}"
)

c2.metric(
    "Total Columns",
    f"{len(df.columns):,}"
)

c3.metric(
    "Dataset Type",
    "Churn Analysis Available"
    if has_churn_target
    else "General Analytics Only"
)


if not has_churn_target:

    st.warning(
        "Churn prediction is unavailable for this dataset. "
        "A valid binary churn/attrition/dropout target and a "
        "confirmed positive class are required."
    )

    st.subheader("Active Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.caption(
        "Select a valid target column and positive class "
        "in the Custom Dataset page to enable churn prediction."
    )

    st.stop()


# =====================================
# TARGET VALIDATION
# =====================================

target_values = df[target_column].dropna()

normalized_target_values = target_values.map(
    normalize_label
)

unique_target_values = (
    normalized_target_values.dropna().unique().tolist()
)

if len(unique_target_values) != 2:

    st.error(
        "The selected target must contain exactly two "
        "classes for binary churn prediction."
    )

    st.stop()


normalized_positive_label = normalize_label(
    positive_label
)

if normalized_positive_label not in unique_target_values:

    st.error(
        "The configured positive class was not found "
        "in the selected target column."
    )

    st.stop()


positive_mask = (
    df[target_column].map(normalize_label)
    == normalized_positive_label
)

churned_count = int(positive_mask.sum())

retained_count = len(df) - churned_count

if churned_count == 0 or retained_count == 0:

    st.error(
        "Both positive and negative target classes "
        "must contain records to train a model."
    )

    st.stop()


churn_rate = (
    churned_count / len(df)
) * 100


c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Records",
    f"{len(df):,}"
)

c2.metric(
    "Positive Target Records",
    f"{churned_count:,}"
)

c3.metric(
    "Historical Positive Rate",
    f"{churn_rate:.2f}%"
)

st.caption(
    f"Target column: {target_column} | "
    f"Positive class: {positive_label}"
)

st.divider()


# =====================================
# TRAIN DATASET-SPECIFIC MODEL
# =====================================

@st.cache_resource(show_spinner=False)
def get_dataset_model(
    active_dataset_key,
    _active_df,
    active_target,
    active_positive_label,
    active_id_column
):
    """
    Train and save a model for the active dataset.

    Dataset key is part of the cache identity.
    """

    training_result = train_custom_churn_model(
        _active_df.copy(),
        target_column=active_target,
        positive_label=active_positive_label,
        id_column=active_id_column
    )

    saved_result = save_custom_best_model(
        training_result
    )

    return {
        "model": saved_result["model"],
        "model_name": saved_result["model_name"],
        "training_result": training_result,
        "feature_columns": training_result["feature_columns"],
        "dataset_key": active_dataset_key,
        "model_path": saved_result["model_path"]
    }


try:

    with st.spinner(
        f"Training model for {dataset_name}..."
    ):

        model_package = get_dataset_model(
            dataset_key,
            df,
            target_column,
            positive_label,
            id_column
        )

    prediction_model = model_package["model"]

    model_name = model_package["model_name"]

    feature_columns = model_package["feature_columns"]

except Exception as error:

    st.error(
        f"Unable to train the active dataset model: {error}"
    )

    st.info(
        "Check that both target classes have enough records "
        "and that usable feature columns are available."
    )

    st.stop()


st.success(
    f"Active ML Model: {model_name}"
)

st.caption(
    f"Dataset-specific model artifact: {model_package['model_path']}"
)

st.divider()


# =====================================
# FEATURE PREPARATION
# =====================================

excluded_columns = [
    target_column,
    "_churn_flag",
    "_churn_status"
]

if id_column and id_column in df.columns:

    excluded_columns.append(id_column)


valid_feature_columns = [
    column
    for column in feature_columns
    if column in df.columns
    and column not in excluded_columns
]


if not valid_feature_columns:

    st.error(
        "No usable feature columns are available for prediction."
    )

    st.stop()


def prepare_features(data):

    """
    Keep exactly the feature columns used during training.
    """

    features = data.copy()

    features = features.reindex(
        columns=valid_feature_columns
    )

    return features


# =====================================
# PREDICTION FUNCTION
# =====================================

def predict_churn(customer_features):

    features = prepare_features(
        customer_features
    )

    probabilities = prediction_model.predict_proba(
        features
    )

    predictions = prediction_model.predict(
        features
    )

    probability = (
        float(probabilities[0][1]) * 100
    )

    if probability >= 50:

        category = "High"

    elif probability >= 25:

        category = "Medium"

    else:

        category = "Low"

    return (
        probability,
        category,
        int(predictions[0])
    )


# =====================================
# GENERIC RETENTION GUIDANCE
# =====================================

def show_retention_guidance():

    st.info(
        "Review this record's engagement, service experience, "
        "account activity and recent interactions. Select retention "
        "actions according to your organisation's business policies."
    )

    st.caption(
        "This is general guidance, not an automated recommendation "
        "based on industry-specific rules."
    )


# =====================================
# SAVE PREDICTION
# =====================================

def save_prediction_to_mysql(
    customer_id,
    probability,
    category,
    prediction_type
):

    try:

        saved = save_prediction(
            customer_id=customer_id,
            churn_probability=float(probability),
            risk_category=str(category),
            model_name=str(model_name),
            prediction_type=str(prediction_type),
            dataset_key=str(dataset_key)
        )

        return bool(saved)

    except Exception as error:

        st.error(
            f"Database error: {error}"
        )

        return False


# =====================================
# ANALYSIS TABS
# =====================================

tab1, tab2 = st.tabs([
    "👤 Existing Customer Prediction",
    "📝 Manual ML Prediction"
])


# =====================================
# TAB 1: EXISTING CUSTOMER
# =====================================

with tab1:

    st.subheader(
        "Select Existing Record"
    )

    if id_column and id_column in df.columns:

        labels = []

        for index, value in enumerate(df[id_column]):

            labels.append(
                f"{value} | Row {index + 1}"
            )

    else:

        labels = [
            f"Record {index + 1}"
            for index in range(len(df))
        ]


    selected_index = st.selectbox(
        "Choose Customer / Record",
        options=range(len(df)),
        format_func=lambda index: labels[index],
        key=f"prediction_record_{dataset_key}"
    )

    customer = df.iloc[selected_index].copy()

    # Define record ID before database checks.

    record_id = (
        str(customer[id_column])
        if id_column and id_column in customer.index
        else f"Record-{selected_index + 1}"
    )

    st.divider()

    st.subheader(
        "Record Overview"
    )

    profile_columns = [
        column
        for column in df.columns
        if column not in [
            "_churn_flag",
            "_churn_status"
        ]
    ]

    overview_columns = st.columns(3)

    overview_fields = profile_columns[:3]

    for index, column in enumerate(overview_fields):

        value = customer[column]

        if pd.isna(value):
            value = "Not Available"

        overview_columns[index].metric(
            column,
            str(value)[:40]
        )


    st.subheader(
        "Record Profile"
    )

    profile_data = pd.DataFrame({
        "Attribute": profile_columns,
        "Value": [
            str(customer[column])
            if pd.notna(customer[column])
            else "Not Available"
            for column in profile_columns
        ]
    })

    st.dataframe(
        profile_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # =====================================
    # HISTORICAL TARGET STATUS
    # =====================================

    st.subheader(
        "Historical Target Status"
    )

    historical_status = customer[target_column]

    if normalize_label(historical_status) == normalized_positive_label:

        st.error(
            f"Observed positive target status: {historical_status}"
        )

    else:

        st.success(
            f"Observed negative target status: {historical_status}"
        )

    st.caption(
        "This is the actual historical target value, "
        "not an ML prediction."
    )

    st.divider()

    # =====================================
    # MACHINE LEARNING PREDICTION
    # =====================================

    st.subheader(
        "Machine Learning Prediction"
    )

    try:

        customer_features = pd.DataFrame(
            [customer.to_dict()]
        )

        probability, ml_category, prediction = predict_churn(
            customer_features
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Positive-Class Probability",
            f"{probability:.2f}%"
        )

        col2.metric(
            "ML Risk Category",
            ml_category
        )

        st.progress(
            min(
                1.0,
                max(0.0, probability / 100)
            )
        )

        if ml_category == "High":

            st.error(
                "High predicted risk. Review this record with priority."
            )

        elif ml_category == "Medium":

            st.warning(
                "Medium predicted risk. Monitor this record."
            )

        else:

            st.success(
                "Low predicted risk based on the model output."
            )

        st.caption(
            "Risk bands: Low < 25%, Medium 25–49.99%, "
            "High >= 50%. These are analytical thresholds, "
            "not calibrated business probabilities."
        )

        st.divider()

        st.subheader(
            "Retention Guidance"
        )

        show_retention_guidance()

        # =====================================
        # PREDICTION CHART
        # =====================================

        comparison_df = pd.DataFrame({
            "Assessment": [
                "ML Positive-Class Probability"
            ],
            "Score": [
                probability
            ]
        })

        fig = px.bar(
            comparison_df,
            x="Assessment",
            y="Score",
            range_y=[0, 100],
            text_auto=".2f",
            title="Prediction Probability"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        # =====================================
        # SAVE EXISTING CUSTOMER PREDICTION
        # =====================================

        if DATABASE_ENABLED:

            st.divider()

            st.subheader(
                "Save Prediction to MySQL"
            )

            save_key = (
                f"{dataset_key}_{record_id}_"
                f"{probability:.2f}_{model_name}"
            )

            already_saved = (
                save_key
                in st.session_state.saved_existing_predictions
            )

            if st.button(
                "💾 Save Prediction to MySQL",
                key=f"save_existing_{dataset_key}",
                disabled=already_saved,
                use_container_width=True
            ):

                with st.spinner(
                    "Saving prediction..."
                ):

                    saved = save_prediction_to_mysql(
                        customer_id=record_id,
                        probability=probability,
                        category=ml_category,
                        prediction_type="Existing Customer"
                    )

                if saved:

                    st.session_state.saved_existing_predictions.add(
                        save_key
                    )

                    st.success(
                        "Prediction saved successfully."
                    )

                    st.rerun()

                else:

                    st.error(
                        "Unable to save prediction."
                    )

            if already_saved:

                st.success(
                    "This prediction has already been saved "
                    "during this session."
                )

        # =====================================
        # DOWNLOAD REPORT
        # =====================================

        report = pd.DataFrame({
            "Metric": [
                "Dataset",
                "Record",
                "Target Column",
                "Positive Class",
                "Historical Target Status",
                "ML Model",
                "Predicted Positive-Class Probability",
                "ML Risk Category"
            ],

            "Value": [
                dataset_name,
                record_id,
                target_column,
                positive_label,
                str(historical_status),
                model_name,
                round(probability, 2),
                ml_category
            ]
        })

        st.download_button(
            "Download Prediction Report (CSV)",
            data=report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="ChurnWatch_Customer_Prediction.csv",
            mime="text/csv",
            key=f"download_existing_{dataset_key}"
        )

        st.warning(
            "This record belongs to the training dataset. "
            "It may have been used during model training, so this "
            "prediction is not an independent test result."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# =====================================
# TAB 2: MANUAL ML PREDICTION
# =====================================

with tab2:

    st.subheader(
        "Manual Customer Prediction"
    )

    st.write(
        "Enter values for the detected model features. "
        "The same feature columns used during training are required."
    )

    # =====================================
    # DEFAULT FEATURE VALUES
    # =====================================

    defaults_for_features = {}

    for column in valid_feature_columns:

        series = df[column]

        if pd.api.types.is_numeric_dtype(series):

            median_value = series.median()

            if pd.isna(median_value):
                median_value = 0

            defaults_for_features[column] = float(
                median_value
            )

        else:

            modes = series.dropna().mode()

            if not modes.empty:

                defaults_for_features[column] = modes.iloc[0]

            else:

                defaults_for_features[column] = "Unknown"


    # =====================================
    # MANUAL INPUT FORM
    # =====================================

    with st.form(
        f"manual_prediction_form_{dataset_key}"
    ):

        manual_values = {}

        form_columns = st.columns(2)

        for index, column in enumerate(valid_feature_columns):

            with form_columns[index % 2]:

                series = df[column]

                if pd.api.types.is_numeric_dtype(series):

                    default_value = defaults_for_features[column]

                    manual_values[column] = st.number_input(
                        column,
                        value=float(default_value),
                        key=f"manual_{dataset_key}_{column}"
                    )

                else:

                    options = (
                        series.dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    options = sorted(options)

                    if 0 < len(options) <= 100:

                        default_value = str(
                            defaults_for_features[column]
                        )

                        default_index = (
                            options.index(default_value)
                            if default_value in options
                            else 0
                        )

                        manual_values[column] = st.selectbox(
                            column,
                            options=options,
                            index=default_index,
                            key=f"manual_{dataset_key}_{column}"
                        )

                    else:

                        manual_values[column] = st.text_input(
                            column,
                            value=str(
                                defaults_for_features[column]
                            ),
                            key=f"manual_{dataset_key}_{column}"
                        )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )


    if submitted:

        try:

            manual_customer = pd.DataFrame(
                [manual_values],
                columns=valid_feature_columns
            )

            probability, ml_category, prediction = predict_churn(
                manual_customer
            )

            st.session_state.manual_prediction_result = {
                "dataset_key": dataset_key,
                "dataset_name": dataset_name,
                "values": manual_values,
                "probability": probability,
                "ml_category": ml_category,
                "model_name": model_name
            }

        except Exception as error:

            st.error(
                f"Manual prediction failed: {error}"
            )

            st.session_state.manual_prediction_result = None


    # =====================================
    # DISPLAY MANUAL PREDICTION RESULT
    # =====================================

    result = st.session_state.manual_prediction_result

    if (
        result is not None
        and result.get("dataset_key") == dataset_key
    ):

        probability = result["probability"]

        ml_category = result["ml_category"]

        st.divider()

        st.subheader(
            "ML Prediction Results"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Positive-Class Probability",
            f"{probability:.2f}%"
        )

        col2.metric(
            "ML Risk Category",
            ml_category
        )

        st.progress(
            min(
                1.0,
                max(0.0, probability / 100)
            )
        )

        if ml_category == "High":

            st.error(
                "High predicted risk."
            )

        elif ml_category == "Medium":

            st.warning(
                "Medium predicted risk."
            )

        else:

            st.success(
                "Low predicted risk."
            )

        st.caption(
            "Risk bands are analytical thresholds, "
            "not calibrated business probabilities."
        )

        st.divider()

        st.subheader(
            "Entered Record"
        )

        entered_df = pd.DataFrame(
            list(result["values"].items()),
            columns=["Feature", "Value"]
        )

        st.dataframe(
            entered_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Retention Guidance"
        )

        show_retention_guidance()

        # =====================================
        # SAVE MANUAL PREDICTION
        # =====================================

        if DATABASE_ENABLED:

            st.divider()

            st.subheader(
                "Save Manual Prediction"
            )

            save_key = (
                f"{dataset_key}_manual_"
                f"{probability:.2f}_{model_name}"
            )

            already_saved = (
                save_key
                in st.session_state.saved_manual_predictions
            )

            if st.button(
                "💾 Save Manual Prediction to MySQL",
                key=f"save_manual_{dataset_key}",
                disabled=already_saved,
                use_container_width=True
            ):

                with st.spinner(
                    "Saving manual prediction..."
                ):

                    saved = save_prediction_to_mysql(
                        customer_id=None,
                        probability=probability,
                        category=ml_category,
                        prediction_type="Manual"
                    )

                if saved:

                    st.session_state.saved_manual_predictions.add(
                        save_key
                    )

                    st.success(
                        "Manual prediction saved successfully."
                    )

                    st.rerun()

                else:

                    st.error(
                        "Unable to save manual prediction."
                    )

            if already_saved:

                st.success(
                    "This manual prediction has already been saved "
                    "during this session."
                )

        # =====================================
        # DOWNLOAD MANUAL REPORT
        # =====================================

        result_df = pd.DataFrame({
            "Metric": [
                "Dataset",
                "ML Model",
                "Predicted Positive-Class Probability",
                "ML Risk Category"
            ] + list(result["values"].keys()),

            "Value": [
                result["dataset_name"],
                result["model_name"],
                round(probability, 2),
                ml_category
            ] + list(result["values"].values())
        })

        st.download_button(
            "Download ML Prediction Report (CSV)",
            data=result_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="ChurnWatch_Manual_Prediction.csv",
            mime="text/csv",
            key=f"download_manual_{dataset_key}"
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Dataset-Aware Churn Prediction | "
    "Python, Pandas, Streamlit and Plotly"
)
