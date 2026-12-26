
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

from src.database import save_prediction, is_database_configured

from src.data_loader import load_data
from src.churn_model import train_and_compare_models, save_best_model
from src.customer_insights import (
    get_customer_risk,
    get_retention_recommendations
)

DATABASE_ENABLED = is_database_configured()


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Churn Prediction | ChurnWatch",
    page_icon="🔮",
    layout="wide"
)


# =====================================
# SESSION STATE INITIALIZATION
# =====================================

if "saved_existing_predictions" not in st.session_state:
    st.session_state.saved_existing_predictions = set()

if "saved_manual_predictions" not in st.session_state:
    st.session_state.saved_manual_predictions = set()

if "manual_prediction_result" not in st.session_state:
    st.session_state.manual_prediction_result = None


# =====================================
# CHART THEME
# =====================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(l=20, r=20, t=60, b=20),
        title_font_size=17
    )

    return fig


# =====================================
# LOAD DATA
# =====================================

@st.cache_data(ttl=300)
def get_data():
    return load_data(source="csv")


try:

    df = get_data()

    if df is None or df.empty:
        st.warning("No customer data available.")
        st.stop()

except Exception as error:

    st.error(f"Unable to load customer data: {error}")
    st.stop()



# =====================================
# LOAD TRAINED ML MODEL
# =====================================

@st.cache_resource(show_spinner=False)
def get_prediction_model():

    project_root = Path(__file__).resolve().parent.parent

    model_path = (
        project_root
        / "models"
        / "best_churn_model_numpy.joblib"
    )

    if model_path.exists():

        model = joblib.load(model_path)

        return model, "Saved NumPy Model"

    training_result = train_and_compare_models(df)

    saved_model = save_best_model(training_result)

    return saved_model["model"], saved_model["model_name"]


try:

    with st.spinner("Loading trained churn prediction model..."):

        prediction_model, model_name = get_prediction_model()

except Exception as error:

    st.error(f"Unable to load ML model: {error}")
    st.stop()


# =====================================
# DATA VALIDATION
# =====================================

required_columns = [
    "customerID",
    "tenure",
    "MonthlyCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "Partner",
    "Dependents",
    "Churn"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


df = df.copy()

df["customerID"] = (
    df["customerID"].astype(str).str.strip()
)

df["tenure"] = pd.to_numeric(
    df["tenure"],
    errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)

df = df.dropna(
    subset=["customerID", "tenure", "MonthlyCharges"]
)

if df.empty:

    st.warning("No valid customer records available.")
    st.stop()


# =====================================
# ML PREDICTION FUNCTION
# =====================================

def predict_churn(customer_features):

    features = customer_features.copy()

    features = features.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    probability = prediction_model.predict_proba(
        features
    )[0][1]

    prediction = prediction_model.predict(
        features
    )[0]

    probability_percent = probability * 100

    if probability_percent >= 50:
        category = "High"

    elif probability_percent >= 25:
        category = "Medium"

    else:
        category = "Low"

    return (
        probability_percent,
        category,
        int(prediction)
    )


# =====================================
# RETENTION RECOMMENDATIONS
# =====================================

def show_recommendations(customer):

    try:

        recommendations = get_retention_recommendations(
            customer
        )

        if recommendations:

            for index, recommendation in enumerate(
                recommendations,
                start=1
            ):

                st.info(
                    f"**Recommendation {index}**\n\n"
                    f"{recommendation}"
                )

        else:

            st.success(
                "No specific recommendations available."
            )

    except Exception as error:

        st.warning(
            f"Recommendations unavailable: {error}"
        )


# =====================================
# SAVE PREDICTION FUNCTION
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
            prediction_type=str(prediction_type)
        )

        if saved:
            return True

        st.error("Prediction could not be saved to MySQL.")
        return False

    except Exception as error:
        st.error(f"Database error: {error}")
        return False

# =====================================
# HEADER
# =====================================

st.title("🔮 Customer Churn Prediction")

st.write(
    "Predict customer churn probability using a trained "
    "Machine Learning model and identify retention opportunities."
)

st.success(
    f"Active ML Model: {model_name}"
)

st.caption(
    "ML prediction uses the saved trained model. "
    "Rule-based assessment is displayed separately."
)

st.divider()


# =====================================
# OVERVIEW METRICS
# =====================================

total_customers = len(df)

churned_count = (
    df["Churn"].astype(str).str.strip().str.lower() == "yes"
).sum()

retained_count = (
    df["Churn"].astype(str).str.strip().str.lower() == "no"
).sum()

churn_rate = (
    churned_count / total_customers * 100
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

c2.metric(
    "Churned Customers",
    f"{churned_count:,}"
)

c3.metric(
    "Historical Churn Rate",
    f"{churn_rate:.2f}%"
)

st.divider()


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

    st.subheader("Select Existing Customer")

    customer_ids = sorted(
        df["customerID"].unique().tolist()
    )

    selected_id = st.selectbox(
        "Choose Customer ID",
        customer_ids,
        key="prediction_customer"
    )

    customer_data = df[
        df["customerID"] == selected_id
    ]

    if customer_data.empty:

        st.warning("Customer not found.")

    else:

        customer = customer_data.iloc[0]

        st.divider()

        st.subheader("Customer Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Tenure",
            f"{customer['tenure']:.0f} months"
        )

        c2.metric(
            "Monthly Charges",
            f"${customer['MonthlyCharges']:,.2f}"
        )

        c3.metric(
            "Contract",
            str(customer["Contract"])
        )

        st.subheader("Customer Profile")

        profile_columns = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "InternetService",
            "PaymentMethod",
            "PaperlessBilling"
        ]

        profile = {
            column: customer[column]
            for column in profile_columns
            if column in customer.index
        }

        st.dataframe(
            pd.DataFrame(
                profile.items(),
                columns=["Attribute", "Value"]
            ),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Historical churn status

        st.subheader("Historical Churn Status")

        churn_status = str(
            customer["Churn"]
        ).strip().lower()

        if churn_status == "yes":

            st.error(
                "This customer has already churned in the historical dataset."
            )

        elif churn_status == "no":

            st.success(
                "This customer is marked as retained in the historical dataset."
            )

        st.caption(
            "Historical churn status is an observed label, "
            "not an ML prediction."
        )

        st.divider()

        # ML prediction

        st.subheader("Machine Learning Prediction")

        try:

            customer_features = pd.DataFrame(
                [customer.drop(
                    labels=["customerID", "Churn"],
                    errors="ignore"
                ).to_dict()]
            )

            probability, ml_category, prediction = predict_churn(
                customer_features
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Churn Probability",
                f"{probability:.2f}%"
            )

            col2.metric(
                "ML Risk Category",
                ml_category
            )

            st.progress(
                min(1.0, max(0.0, probability / 100))
            )

            if ml_category == "High":

                st.error(
                    "High ML Risk: This customer may need priority retention attention."
                )

            elif ml_category == "Medium":

                st.warning(
                    "Medium ML Risk: Monitor this customer's engagement."
                )

            else:

                st.success(
                    "Low ML Risk: Continue regular customer engagement."
                )

            st.caption(
                "Risk categories use analytical thresholds: "
                "Low < 25%, Medium 25–49.99%, High >= 50%. "
                "They are not calibrated business probabilities."
            )

            st.divider()

            # Rule-based assessment

            st.subheader("Rule-Based Risk Assessment")

            risk_score, rule_category = get_customer_risk(
                customer
            )

            risk_score = max(
                0,
                min(100, float(risk_score))
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Rule-Based Risk Score",
                f"{risk_score:.0f}/100"
            )

            col2.metric(
                "Rule-Based Category",
                str(rule_category)
            )

            st.progress(risk_score / 100)

            st.caption(
                "Rule-based score and ML probability are two different "
                "assessment methods and should not be treated as equivalent."
            )

            # Comparison chart

            comparison_df = pd.DataFrame({
                "Assessment": [
                    "ML Churn Probability",
                    "Rule-Based Risk Score"
                ],
                "Score": [
                    probability,
                    risk_score
                ]
            })

            fig = px.bar(
                comparison_df,
                x="Assessment",
                y="Score",
                range_y=[0, 100],
                text_auto=".2f",
                title="Customer Risk Assessment Comparison"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.divider()

            st.subheader("Retention Recommendations")

            show_recommendations(customer)

            # =====================================
            # SAVE EXISTING CUSTOMER PREDICTION
            # =====================================

            if DATABASE_ENABLED:

                st.divider()

                st.subheader("Save Prediction to MySQL")

                existing_save_key = (
                    f"{selected_id}_{probability:.2f}_{ml_category}_{model_name}"
                )

                already_saved = (
                    existing_save_key
                    in st.session_state.saved_existing_predictions
                )

                if st.button(
                    "💾 Save Prediction to MySQL",
                    key="save_existing_prediction",
                    disabled=already_saved,
                    use_container_width=True
                ):

                    with st.spinner("Saving prediction..."):

                        saved = save_prediction_to_mysql(
                            customer_id=selected_id,
                            probability=probability,
                            category=ml_category,
                            prediction_type="Existing Customer"
                        )

                    if saved:

                        st.session_state.saved_existing_predictions.add(
                            existing_save_key
                        )

                        st.success(
                            f"Prediction for customer {selected_id} saved successfully!"
                        )

                        st.rerun()

                    else:

                        st.error(
                            "Unable to save prediction. Check database connection and terminal errors."
                        )

                if already_saved:

                    st.success(
                        "This prediction has already been saved during this session."
                    )

            # Download prediction report - available with or without MySQL

            prediction_report = pd.DataFrame({
                "Metric": [
                    "Customer ID",
                    "Historical Churn Status",
                    "ML Model",
                    "Predicted Churn Probability",
                    "ML Risk Category",
                    "Rule-Based Risk Score",
                    "Rule-Based Risk Category"
                ],
                "Value": [
                    selected_id,
                    churn_status,
                    model_name,
                    round(probability, 2),
                    ml_category,
                    round(risk_score, 2),
                    rule_category
                ]
            })

            st.download_button(
                "Download Prediction Report (CSV)",
                data=prediction_report.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="ChurnWatch_Customer_Prediction.csv",
                mime="text/csv",
                key="download_existing_prediction"
            )

            st.warning(
                "This customer comes from the model's original dataset. "
                "The model may have seen this record during training, "
                "so this individual prediction is not an independent test."
            )

        except Exception as error:

            st.error(
                f"ML prediction failed: {error}"
            )


# =====================================
# TAB 2: MANUAL CUSTOMER PREDICTION
# =====================================

with tab2:

    st.subheader("Manual Customer ML Prediction")

    st.write(
        "Enter customer details to estimate churn probability "
        "using the trained Machine Learning model."
    )

    template = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    ).iloc[[0]].copy()

    with st.form("manual_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=100,
                value=12
            )

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=1000.0,
                value=70.0
            )

            contract = st.selectbox(
                "Contract",
                sorted(df["Contract"].dropna().unique())
            )

            payment_method = st.selectbox(
                "Payment Method",
                sorted(df["PaymentMethod"].dropna().unique())
            )

        with col2:

            internet_service = st.selectbox(
                "Internet Service",
                sorted(df["InternetService"].dropna().unique())
            )

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # =====================================
    # PROCESS MANUAL PREDICTION
    # =====================================

    if submitted:

        try:

            manual_customer = template.copy()

            manual_customer.loc[
                manual_customer.index[0], "tenure"
            ] = tenure

            manual_customer.loc[
                manual_customer.index[0], "MonthlyCharges"
            ] = monthly_charges

            manual_customer.loc[
                manual_customer.index[0], "Contract"
            ] = contract

            manual_customer.loc[
                manual_customer.index[0], "PaymentMethod"
            ] = payment_method

            manual_customer.loc[
                manual_customer.index[0], "InternetService"
            ] = internet_service

            manual_customer.loc[
                manual_customer.index[0], "Partner"
            ] = partner

            manual_customer.loc[
                manual_customer.index[0], "Dependents"
            ] = dependents

            probability, ml_category, prediction = predict_churn(
                manual_customer
            )

            manual_customer_dict = {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "Contract": contract,
                "PaymentMethod": payment_method,
                "InternetService": internet_service,
                "Partner": partner,
                "Dependents": dependents
            }

            risk_score, rule_category = get_customer_risk(
                manual_customer_dict
            )

            risk_score = max(
                0,
                min(100, float(risk_score))
            )

            st.session_state.manual_prediction_result = {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "Contract": contract,
                "PaymentMethod": payment_method,
                "InternetService": internet_service,
                "Partner": partner,
                "Dependents": dependents,
                "probability": probability,
                "ml_category": ml_category,
                "risk_score": risk_score,
                "rule_category": rule_category,
                "model_name": model_name
            }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.session_state.manual_prediction_result = None

    # =====================================
    # DISPLAY STORED MANUAL PREDICTION
    # =====================================

    result = st.session_state.manual_prediction_result

    if result is not None:

        probability = result["probability"]
        ml_category = result["ml_category"]
        risk_score = result["risk_score"]
        rule_category = result["rule_category"]

        st.divider()

        st.subheader("ML Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Churn Probability",
            f"{probability:.2f}%"
        )

        col2.metric(
            "ML Risk Category",
            ml_category
        )

        st.progress(
            min(1.0, max(0.0, probability / 100))
        )

        if ml_category == "High":

            st.error(
                "High Risk: Consider reviewing retention opportunities."
            )

        elif ml_category == "Medium":

            st.warning(
                "Medium Risk: Monitor customer engagement and satisfaction."
            )

        else:

            st.success(
                "Low Risk: Maintain regular customer engagement."
            )

        st.caption(
            "Low < 25%, Medium 25–49.99%, High >= 50%. "
            "These are analytical thresholds, not calibrated probabilities."
        )

        st.divider()

        # Rule-based comparison

        st.subheader("Rule-Based Assessment Comparison")

        col1, col2 = st.columns(2)

        col1.metric(
            "Rule-Based Risk Score",
            f"{risk_score:.0f}/100"
        )

        col2.metric(
            "Rule-Based Category",
            str(rule_category)
        )

        comparison_df = pd.DataFrame({
            "Assessment": [
                "ML Churn Probability",
                "Rule-Based Risk Score"
            ],
            "Score": [
                probability,
                risk_score
            ]
        })

        fig = px.bar(
            comparison_df,
            x="Assessment",
            y="Score",
            range_y=[0, 100],
            text_auto=".2f",
            title="Risk Assessment Comparison"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.divider()

        st.subheader("Retention Recommendations")

        manual_customer_dict = {
            "tenure": result["tenure"],
            "MonthlyCharges": result["MonthlyCharges"],
            "Contract": result["Contract"],
            "PaymentMethod": result["PaymentMethod"],
            "InternetService": result["InternetService"],
            "Partner": result["Partner"],
            "Dependents": result["Dependents"]
        }

        show_recommendations(manual_customer_dict)

        # =====================================
        # SAVE MANUAL PREDICTION TO MYSQL
        # =====================================

        if DATABASE_ENABLED:

            st.divider()

            st.subheader("Save Manual Prediction to MySQL")

            manual_save_key = "|".join([
                str(result["tenure"]),
                str(result["MonthlyCharges"]),
                str(result["Contract"]),
                str(result["PaymentMethod"]),
                str(result["InternetService"]),
                str(result["Partner"]),
                str(result["Dependents"]),
                f"{probability:.2f}",
                str(model_name)
            ])

            already_saved = (
                manual_save_key
                in st.session_state.saved_manual_predictions
            )

            if st.button(
                "💾 Save Manual Prediction to MySQL",
                key="save_manual_prediction",
                disabled=already_saved,
                use_container_width=True
            ):

                with st.spinner("Saving manual prediction..."):

                    saved = save_prediction_to_mysql(
                        customer_id=None,
                        probability=probability,
                        category=ml_category,
                        prediction_type="Manual"
                    )

                if saved:

                    st.session_state.saved_manual_predictions.add(
                        manual_save_key
                    )

                    st.success(
                        "Manual prediction saved successfully!"
                    )

                    st.rerun()

                else:

                    st.error(
                        "Unable to save manual prediction. Check database connection and terminal errors."
                    )

            if already_saved:

                st.success(
                    "This manual prediction has already been saved during this session."
                )

        # Download report - available with or without MySQL

        result_df = pd.DataFrame({
            "Metric": [
                "Tenure",
                "Monthly Charges",
                "Contract",
                "Payment Method",
                "Internet Service",
                "Partner",
                "Dependents",
                "ML Model",
                "Predicted Churn Probability",
                "ML Risk Category",
                "Rule-Based Risk Score",
                "Rule-Based Risk Category"
            ],
            "Value": [
                result["tenure"],
                result["MonthlyCharges"],
                result["Contract"],
                result["PaymentMethod"],
                result["InternetService"],
                result["Partner"],
                result["Dependents"],
                result["model_name"],
                round(probability, 2),
                ml_category,
                round(risk_score, 2),
                rule_category
            ]
        })

        st.download_button(
            "Download ML Prediction Report (CSV)",
            data=result_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="ChurnWatch_ML_Prediction.csv",
            mime="text/csv",
            key="download_manual_prediction"
        )

        st.info(
            "For fields not included in this form, the model uses "
            "default values from the first dataset record. "
            "This is an indicative prediction, not a complete "
            "new-customer assessment."
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Churn Prediction | "
    "Python, Pandas, Streamlit, Plotly and Scikit-learn"
)
