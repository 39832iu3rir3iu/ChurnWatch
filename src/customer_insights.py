
import pandas as pd


def get_customer_risk(customer):
    """Calculate a transparent rule-based customer risk score."""

    score = 0

    tenure = pd.to_numeric(
        pd.Series([customer["tenure"]]),
        errors="coerce"
    ).iloc[0]

    monthly_charges = pd.to_numeric(
        pd.Series([customer["MonthlyCharges"]]),
        errors="coerce"
    ).iloc[0]

    if pd.notna(tenure) and tenure <= 12:
        score += 30

    if customer["Contract"] == "Month-to-month":
        score += 30

    if customer["PaymentMethod"] == "Electronic check":
        score += 20

    if customer["InternetService"] == "Fiber optic":
        score += 10

    if pd.notna(monthly_charges) and monthly_charges > 70:
        score += 10

    if score <= 30:
        category = "Low"
    elif score <= 60:
        category = "Medium"
    else:
        category = "High"

    return score, category


def get_retention_recommendations(customer):
    """Generate recommendations based on customer attributes."""

    recommendations = []

    tenure = pd.to_numeric(
        pd.Series([customer["tenure"]]),
        errors="coerce"
    ).iloc[0]

    monthly_charges = pd.to_numeric(
        pd.Series([customer["MonthlyCharges"]]),
        errors="coerce"
    ).iloc[0]

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Offer suitable long-term contract options."
        )

    if pd.notna(tenure) and tenure <= 12:
        recommendations.append(
            "Provide onboarding support and early-stage engagement."
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Offer convenient automatic payment options."
        )

    if pd.notna(monthly_charges) and monthly_charges > 70:
        recommendations.append(
            "Review the customer's plan and available pricing options."
        )

    if customer["Dependents"] == "No":
        recommendations.append(
            "Explore service bundles that match the customer's needs."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular engagement and monitor customer satisfaction."
        )

    return recommendations
