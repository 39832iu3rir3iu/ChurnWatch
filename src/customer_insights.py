
import pandas as pd


# =====================================
# SAFE VALUE HELPERS
# =====================================

def get_value(customer, column, default=None):
    """Safely retrieve a customer attribute."""

    if customer is None:
        return default

    try:
        if isinstance(customer, pd.Series):
            value = customer.get(column, default)

        elif isinstance(customer, dict):
            value = customer.get(column, default)

        else:
            value = getattr(customer, column, default)

        if pd.isna(value):
            return default

        return value

    except (TypeError, ValueError):
        return default


def to_number(value):
    """Convert a value to numeric safely."""

    try:
        result = pd.to_numeric(
            pd.Series([value]),
            errors="coerce"
        ).iloc[0]

        return float(result) if pd.notna(result) else None

    except (TypeError, ValueError):
        return None


# =====================================
# GENERIC CUSTOMER RISK
# =====================================

def get_customer_risk(customer):
    """
    Return a neutral risk score when no model probability
    or validated domain-specific rules are supplied.

    This deliberately avoids assuming telecom-specific
    risk rules for unrelated datasets.
    """

    if customer is None:
        return 0, "Unavailable"

    # Do not generate an invented risk score from arbitrary
    # columns. A trained model should provide the probability.

    probability = get_value(
        customer,
        "churn_probability"
    )

    probability = to_number(probability)

    if probability is None:
        return 0, "Unavailable"

    if not 0 <= probability <= 1:
        return 0, "Unavailable"

    score = round(probability * 100)

    if score < 35:
        category = "Low"
    elif score < 65:
        category = "Medium"
    else:
        category = "High"

    return score, category


# =====================================
# GENERIC RETENTION RECOMMENDATIONS
# =====================================

def get_retention_recommendations(customer):
    """
    Generate general recommendations.

    These are broad suggestions, not predictions or
    confirmed causes of customer churn.
    """

    if customer is None:
        return [
            "Customer information is unavailable. "
            "Review the customer record before taking action."
        ]

    recommendations = []

    # Check for missing information.

    available_values = [
        value
        for value in customer.values()
        if pd.notna(value)
    ] if isinstance(customer, pd.Series) else (
        [
            value
            for value in customer.values()
            if pd.notna(value)
        ] if isinstance(customer, dict) else []
    )

    if not available_values:
        return [
            "Customer information is incomplete. "
            "Review the available record."
        ]

    # Model probability, if already available.

    probability = to_number(
        get_value(customer, "churn_probability")
    )

    if probability is not None and 0 <= probability <= 1:

        if probability >= 0.65:
            recommendations.append(
                "Prioritize this customer for a retention review."
            )

        elif probability >= 0.35:
            recommendations.append(
                "Monitor customer engagement and review possible concerns."
            )

        else:
            recommendations.append(
                "Continue regular customer engagement and service monitoring."
            )

    # Generic customer engagement suggestions.

    recommendations.extend([
        "Review recent customer feedback and unresolved concerns.",
        "Check whether the current product or service meets customer expectations.",
        "Consider relevant support or engagement improvements.",
        "Evaluate customer satisfaction before proposing changes."
    ])

    return recommendations


# =====================================
# GENERIC CUSTOMER SUMMARY
# =====================================

def get_customer_summary(customer):
    """Return a safe, generic summary of a customer record."""

    if customer is None:
        return {
            "available": False,
            "message": "Customer record is unavailable."
        }

    if isinstance(customer, pd.Series):
        data = customer.to_dict()

    elif isinstance(customer, dict):
        data = customer.copy()

    else:
        raise TypeError(
            "Customer must be a pandas Series or dictionary."
        )

    return {
        "available": True,
        "attributes": {
            str(key): value
            for key, value in data.items()
            if pd.notna(value)
        },
        "attribute_count": len(data)
    }
