
import pandas as pd


# =====================================
# COMMON HELPERS
# =====================================

def normalize_label(value):
    """Normalize target labels for safe comparison."""

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


def validate_dataframe(df):
    """Validate input dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    return df.copy()


def get_target_mask(df, target_column, positive_label):
    """
    Return valid positive and negative target masks.

    Returns None when a valid binary target is unavailable.
    """

    if not target_column or target_column not in df.columns:
        return None

    if positive_label is None:
        return None

    normalized = df[target_column].map(
        normalize_label
    )

    classes = normalized.dropna().unique()

    if len(classes) != 2:
        return None

    positive_value = normalize_label(
        positive_label
    )

    if positive_value not in classes:
        return None

    valid_mask = normalized.notna()

    positive_mask = (
        valid_mask
        & (normalized == positive_value)
    )

    negative_mask = (
        valid_mask
        & (normalized != positive_value)
    )

    return {
        "normalized_target": normalized,
        "valid_mask": valid_mask,
        "positive_mask": positive_mask,
        "negative_mask": negative_mask,
        "positive_count": int(positive_mask.sum()),
        "negative_count": int(negative_mask.sum()),
        "valid_count": int(valid_mask.sum())
    }


# =====================================
# 1. RETENTION ANALYSIS
# =====================================

def calculate_retention_analysis(
    df,
    target_column=None,
    positive_label=None
):
    """
    Calculate retention metrics from a confirmed binary target.

    Positive target = event of interest, such as churn,
    attrition or dropout.

    Retained records are the opposite class.
    """

    df = validate_dataframe(df)

    target_data = get_target_mask(
        df,
        target_column,
        positive_label
    )

    if target_data is None:

        return {
            "available": False,
            "reason": (
                "A confirmed binary target and positive label "
                "are required for retention analysis."
            ),
            "total_customers": len(df),
            "retained_customers": None,
            "churned_customers": None,
            "retention_rate": None,
            "positive_target_rate": None
        }

    total = target_data["valid_count"]

    positive_count = target_data["positive_count"]

    retained_count = target_data["negative_count"]

    retention_rate = (
        retained_count / total * 100
        if total
        else 0
    )

    positive_rate = (
        positive_count / total * 100
        if total
        else 0
    )

    return {
        "available": True,
        "total_customers": total,
        "retained_customers": retained_count,
        "churned_customers": positive_count,
        "retention_rate": round(retention_rate, 2),
        "positive_target_rate": round(positive_rate, 2)
    }


# =====================================
# 2. HISTORICAL CUSTOMER VALUE
# =====================================

def calculate_customer_lifetime_value(
    df,
    financial_column=None,
    duration_column=None
):
    """
    Calculate a historical value proxy.

    When both mapped columns are available:
        Financial Value × Duration

    This is only a proxy, not predicted future CLV.
    """

    df = validate_dataframe(df)

    if (
        not financial_column
        or financial_column not in df.columns
    ):
        return {
            "available": False,
            "reason": (
                "A mapped financial column is required."
            ),
            "average_historical_value": None,
            "total_historical_value": None,
            "valid_records": 0
        }

    financial = pd.to_numeric(
        df[financial_column],
        errors="coerce"
    )

    # If duration is not mapped, report the financial
    # column's average and total without inventing CLV.
    if (
        not duration_column
        or duration_column not in df.columns
    ):

        valid = financial.dropna()

        if valid.empty:
            return {
                "available": False,
                "reason": (
                    "The mapped financial column has no "
                    "valid numeric values."
                ),
                "average_historical_value": None,
                "total_historical_value": None,
                "valid_records": 0
            }

        return {
            "available": True,
            "calculation_type": "Financial value summary",
            "average_historical_value": round(
                float(valid.mean()), 2
            ),
            "total_historical_value": round(
                float(valid.sum()), 2
            ),
            "valid_records": int(valid.count()),
            "duration_used": False
        }

    duration = pd.to_numeric(
        df[duration_column],
        errors="coerce"
    )

    valid_mask = (
        financial.notna()
        & duration.notna()
        & (duration >= 0)
    )

    # Negative financial values can be valid in some
    # domains, so they are not automatically removed.
    historical_values = (
        financial[valid_mask]
        * duration[valid_mask]
    )

    if historical_values.empty:
        return {
            "available": False,
            "reason": (
                "No valid financial and duration pairs found."
            ),
            "average_historical_value": None,
            "total_historical_value": None,
            "valid_records": 0
        }

    return {
        "available": True,
        "calculation_type": (
            "Financial value multiplied by duration"
        ),
        "average_historical_value": round(
            float(historical_values.mean()), 2
        ),
        "total_historical_value": round(
            float(historical_values.sum()), 2
        ),
        "valid_records": int(
            historical_values.count()
        ),
        "duration_used": True
    }


# =====================================
# 3. MODEL-INDEPENDENT RISK DATA
# =====================================

def calculate_churn_risk_score(
    df,
    probability_column=None,
    id_column=None
):
    """
    Prepare risk categories from existing model probabilities.

    Does not invent risk scores using fixed telecom rules.

    probability_column must contain probabilities from 0 to 1.
    """

    df = validate_dataframe(df)

    if (
        not probability_column
        or probability_column not in df.columns
    ):

        result = df.copy()

        result["Risk_Score"] = pd.NA

        result["Risk_Category"] = "Unavailable"

        return result

    probabilities = pd.to_numeric(
        df[probability_column],
        errors="coerce"
    )

    valid_probability = (
        probabilities.notna()
        & probabilities.between(0, 1)
    )

    result = df.copy()

    result["Risk_Score"] = (
        probabilities * 100
    ).where(valid_probability)

    result["Risk_Category"] = "Unavailable"

    result.loc[
        valid_probability
        & (probabilities < 0.30),
        "Risk_Category"
    ] = "Low"

    result.loc[
        valid_probability
        & (probabilities >= 0.30)
        & (probabilities < 0.70),
        "Risk_Category"
    ] = "Medium"

    result.loc[
        valid_probability
        & (probabilities >= 0.70),
        "Risk_Category"
    ] = "High"

    return result


# =====================================
# 4. FINANCIAL EXPOSURE ANALYSIS
# =====================================

def calculate_revenue_exposure(
    df,
    target_column=None,
    positive_label=None,
    financial_column=None
):
    """
    Calculate financial exposure associated with
    positive target records.

    Requires an explicitly mapped financial column
    and a confirmed binary target.
    """

    df = validate_dataframe(df)

    if (
        not financial_column
        or financial_column not in df.columns
    ):

        return {
            "available": False,
            "reason": (
                "A mapped financial column is required."
            ),
            "positive_target_records": None,
            "financial_exposure": None,
            "average_financial_value": None
        }

    target_data = get_target_mask(
        df,
        target_column,
        positive_label
    )

    if target_data is None:

        return {
            "available": False,
            "reason": (
                "A confirmed binary target and positive "
                "label are required."
            ),
            "positive_target_records": None,
            "financial_exposure": None,
            "average_financial_value": None
        }

    financial = pd.to_numeric(
        df[financial_column],
        errors="coerce"
    )

    positive_mask = (
        target_data["positive_mask"]
        & financial.notna()
    )

    positive_values = financial[positive_mask]

    if positive_values.empty:

        return {
            "available": False,
            "reason": (
                "No valid financial values found for "
                "positive target records."
            ),
            "positive_target_records": 0,
            "financial_exposure": None,
            "average_financial_value": None
        }

    return {
        "available": True,
        "positive_target_records": int(
            positive_mask.sum()
        ),
        "financial_exposure": round(
            float(positive_values.sum()), 2
        ),
        "average_financial_value": round(
            float(positive_values.mean()), 2
        ),
        "financial_column": financial_column
    }
