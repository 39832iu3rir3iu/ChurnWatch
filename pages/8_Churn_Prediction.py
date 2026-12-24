
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_data
from src.customer_insights import (
    get_customer_risk,
    get_retention_recommendations
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Churn Prediction | ChurnWatch",
    page_icon="🔮",
    layout="wide"
)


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

    return load_data(source="mysql")


try:

    df = get_data()

    if df is None or df.empty:

        st.warning("No customer data available.")
        st.stop()

except Exception as error:

    st.error(f"Unable to load customer data: {error}")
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

    st.error(
        f"Missing required columns: {missing_columns}"
    )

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
    subset=[
        "customerID",
        "tenure",
        "MonthlyCharges"
    ]
)

if df.empty:

    st.warning("No valid customer records available.")
    st.stop()


# =====================================
# HEADER
# =====================================

st.title("🔮 Customer Churn Risk Assessment")

st.write(
    "Explore customer churn status, evaluate potential risk "
    "using rule-based assessment and identify retention "
    "opportunities."
)

st.info(
    "Current assessment engine: Rule-based heuristic. "
    "Machine learning probability prediction is not yet integrated."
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
    "👤 Existing Customer Assessment",
    "📝 Manual Risk Assessment"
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

        st.subheader("Historical Churn Status")

        churn_status = str(
            customer["Churn"]
        ).strip().lower()

        if churn_status == "yes":

            st.error(
                "This customer has already churned."
            )

        elif churn_status == "no":

            st.success(
                "This customer is currently retained."
            )

        else:

            st.warning(
                "Churn status is unavailable."
            )

        st.caption(
            "Historical churn status is an observed dataset label, "
            "not a prediction."
        )

        st.divider()

        st.subheader("Rule-Based Risk Assessment")

        try:

            risk_score, risk_category = get_customer_risk(
                customer
            )

            risk_score = float(risk_score)

            risk_score = max(
                0,
                min(100, risk_score)
            )

            risk_col1, risk_col2 = st.columns(2)

            risk_col1.metric(
                "Risk Score",
                f"{risk_score:.0f}/100"
            )

            risk_col2.metric(
                "Risk Category",
                str(risk_category)
            )

            st.progress(
                risk_score / 100
            )

            if risk_category == "High":

                st.error(
                    "High Risk: Review customer retention needs."
                )

            elif risk_category == "Medium":

                st.warning(
                    "Medium Risk: Monitor customer engagement."
                )

            else:

                st.success(
                    "Low Risk: Continue regular engagement."
                )

            gauge_data = pd.DataFrame({
                "Category": ["Risk Score"],
                "Score": [risk_score]
            })

            fig = px.bar(
                gauge_data,
                x="Category",
                y="Score",
                range_y=[0, 100],
                text_auto=".0f",
                title="Customer Risk Score"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.caption(
                "This score is generated using existing heuristic "
                "rules. It is not an ML-predicted probability."
            )

        except Exception as error:

            st.error(
                f"Risk assessment failed: {error}"
            )

        st.divider()

        st.subheader("Retention Recommendations")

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
# TAB 2: MANUAL RISK ASSESSMENT
# =====================================

with tab2:

    st.subheader("Manual Customer Risk Assessment")

    st.write(
        "Enter customer characteristics to evaluate "
        "their potential churn risk using the existing "
        "rule-based assessment engine."
    )

    with st.form("manual_risk_form"):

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
                sorted(
                    df["PaymentMethod"].dropna().unique()
                )
            )

        with col2:

            internet_service = st.selectbox(
                "Internet Service",
                sorted(
                    df["InternetService"].dropna().unique()
                )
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
            "Analyze Customer Risk",
            use_container_width=True
        )


    if submitted:

        manual_customer = {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "Contract": contract,
            "PaymentMethod": payment_method,
            "InternetService": internet_service,
            "Partner": partner,
            "Dependents": dependents
        }

        st.divider()

        st.subheader("Assessment Results")

        try:

            risk_score, risk_category = get_customer_risk(
                manual_customer
            )

            risk_score = float(risk_score)

            risk_score = max(
                0,
                min(100, risk_score)
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Risk Score",
                f"{risk_score:.0f}/100"
            )

            col2.metric(
                "Risk Category",
                str(risk_category)
            )

            st.progress(
                risk_score / 100
            )

            if risk_category == "High":

                st.error(
                    "High Risk: Review retention opportunities."
                )

            elif risk_category == "Medium":

                st.warning(
                    "Medium Risk: Monitor customer experience."
                )

            else:

                st.success(
                    "Low Risk: Maintain regular engagement."
                )

            st.subheader("Retention Recommendations")

            recommendations = get_retention_recommendations(
                manual_customer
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

                st.info(
                    "No specific recommendations generated."
                )

            result_df = pd.DataFrame({
                "Metric": [
                    "Tenure",
                    "Monthly Charges",
                    "Contract",
                    "Payment Method",
                    "Internet Service",
                    "Risk Score",
                    "Risk Category"
                ],
                "Value": [
                    tenure,
                    monthly_charges,
                    contract,
                    payment_method,
                    internet_service,
                    risk_score,
                    risk_category
                ]
            })

            st.download_button(
                "Download Assessment (CSV)",
                data=result_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="ChurnWatch_Risk_Assessment.csv",
                mime="text/csv",
                key="download_manual_assessment"
            )

        except Exception as error:

            st.error(
                f"Risk assessment failed: {error}"
            )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "ChurnWatch | Customer Risk Assessment | "
    "Python, MySQL, Pandas and Streamlit"
)
