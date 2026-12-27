
import pandas as pd


# =====================================
# HELPER FUNCTIONS
# =====================================

def normalize_label(value):

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


def safe_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def validate_dataframe(df):

    return (
        isinstance(df, pd.DataFrame)
        and not df.empty
    )


# =====================================
# TARGET VALIDATION
# =====================================

def calculate_target_metrics(
    df,
    target_column,
    positive_label
):
    """
    Calculate metrics for a confirmed binary target.
    Invalid or missing target labels are excluded.
    """

    if not validate_dataframe(df):
        return None

    if not target_column:
        return None

    if target_column not in df.columns:
        return None

    if positive_label is None:
        return None

    target = df[target_column].map(
        normalize_label
    )

    valid_mask = target.notna()

    valid_target = target.loc[
        valid_mask
    ]

    classes = valid_target.unique()

    if len(classes) != 2:
        return None

    positive_value = normalize_label(
        positive_label
    )

    if positive_value not in classes:
        return None

    positive_mask = (
        valid_target == positive_value
    )

    positive_count = int(
        positive_mask.sum()
    )

    total_labelled = len(valid_target)

    negative_count = (
        total_labelled - positive_count
    )

    return {
        "total_labelled": total_labelled,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_rate": (
            positive_count / total_labelled * 100
        ),
        "negative_rate": (
            negative_count / total_labelled * 100
        ),
        "valid_mask": valid_mask,
        "positive_mask": positive_mask
    }


# =====================================
# OVERALL BUSINESS PERFORMANCE
# =====================================

def calculate_overall_performance(df):

    if not validate_dataframe(df):
        return {}

    total_records = len(df)

    missing_cells = int(
        df.isna().sum().sum()
    )

    total_cells = (
        len(df) * len(df.columns)
    )

    completeness = (
        (1 - missing_cells / total_cells) * 100
        if total_cells
        else 0
    )

    return {
        "total_records": total_records,
        "total_columns": len(df.columns),
        "missing_cells": missing_cells,
        "completeness": round(completeness, 2),
        "duplicate_records": int(
            df.duplicated().sum()
        )
    }


# =====================================
# CATEGORY ANALYSIS
# =====================================

def calculate_category_analysis(
    df,
    category_column,
    target_column=None,
    positive_label=None
):
    """
    Analyze records by a categorical column.

    Without target:
        Calculate category counts and record share.

    With valid binary target:
        Calculate positive and negative group metrics.
    """

    if not validate_dataframe(df):
        return pd.DataFrame()

    if not category_column:
        return pd.DataFrame()

    if category_column not in df.columns:
        return pd.DataFrame()

    data = df.copy()

    if target_column:

        target_metrics = calculate_target_metrics(
            data,
            target_column,
            positive_label
        )

        if target_metrics is None:
            return pd.DataFrame()

        normalized_target = data[target_column].map(
            normalize_label
        )

        valid_target = normalized_target.notna()

        data = data.loc[
            valid_target
        ].copy()

        data["_positive_flag"] = (
            normalized_target.loc[valid_target]
            == normalize_label(positive_label)
        ).astype(int)

        result = (
            data.groupby(
                category_column,
                dropna=False,
                observed=False
            )
            .agg(
                Records=("_positive_flag", "count"),
                Positive_Records=("_positive_flag", "sum"),
                Positive_Rate=("_positive_flag", "mean")
            )
            .reset_index()
        )

        result["Positive_Rate"] *= 100

        result = result.rename(
            columns={
                category_column: "Category"
            }
        )

        result["Negative_Records"] = (
            result["Records"]
            - result["Positive_Records"]
        )

        return result[
            [
                "Category",
                "Records",
                "Positive_Records",
                "Negative_Records",
                "Positive_Rate"
            ]
        ].sort_values(
            "Positive_Rate",
            ascending=False
        )

    # General category analysis without target

    result = (
        data.groupby(
            category_column,
            dropna=False,
            observed=False
        )
        .size()
        .reset_index(name="Records")
    )

    result = result.rename(
        columns={
            category_column: "Category"
        }
    )

    result["Record_Share"] = (
        result["Records"] / len(data) * 100
    )

    return result.sort_values(
        "Records",
        ascending=False
    )


# =====================================
# NUMERIC ANALYSIS
# =====================================

def calculate_numeric_analysis(
    df,
    numeric_column,
    target_column=None,
    positive_label=None
):
    """
    Calculate numeric statistics.

    If a valid target exists, compare numeric values
    across positive and negative target groups.
    """

    if not validate_dataframe(df):
        return {}

    if not numeric_column:
        return {}

    if numeric_column not in df.columns:
        return {}

    values = safe_numeric(
        df[numeric_column]
    )

    valid_values = values.dropna()

    if valid_values.empty:
        return {}

    result = {
        "column": numeric_column,
        "valid_records": len(valid_values),
        "missing_or_invalid": int(
            values.isna().sum()
        ),
        "average": float(
            valid_values.mean()
        ),
        "median": float(
            valid_values.median()
        ),
        "minimum": float(
            valid_values.min()
        ),
        "maximum": float(
            valid_values.max()
        )
    }

    target_metrics = (
        calculate_target_metrics(
            df,
            target_column,
            positive_label
        )
        if target_column
        else None
    )

    if target_metrics is not None:

        normalized_target = df[target_column].map(
            normalize_label
        )

        positive_value = normalize_label(
            positive_label
        )

        positive_values = values.loc[
            normalized_target == positive_value
        ].dropna()

        negative_values = values.loc[
            normalized_target.notna()
            & (normalized_target != positive_value)
        ].dropna()

        result["positive_average"] = (
            float(positive_values.mean())
            if not positive_values.empty
            else None
        )

        result["negative_average"] = (
            float(negative_values.mean())
            if not negative_values.empty
            else None
        )

        result["positive_records"] = len(
            positive_values
        )

        result["negative_records"] = len(
            negative_values
        )

    return result


# =====================================
# FINANCIAL ANALYSIS
# =====================================

def calculate_financial_analysis(
    df,
    financial_column,
    target_column=None,
    positive_label=None
):
    """
    Calculate financial summaries only when a financial
    column has been explicitly mapped.

    Positive group values represent historical observations,
    not predicted future revenue loss.
    """

    if not validate_dataframe(df):
        return {}

    if not financial_column:
        return {}

    if financial_column not in df.columns:
        return {}

    values = safe_numeric(
        df[financial_column]
    )

    valid_values = values.dropna()

    if valid_values.empty:
        return {}

    result = {
        "column": financial_column,
        "valid_records": len(valid_values),
        "total_value": float(
            valid_values.sum()
        ),
        "average_value": float(
            valid_values.mean()
        ),
        "median_value": float(
            valid_values.median()
        )
    }

    target_metrics = (
        calculate_target_metrics(
            df,
            target_column,
            positive_label
        )
        if target_column
        else None
    )

    if target_metrics is not None:

        normalized_target = df[target_column].map(
            normalize_label
        )

        positive_value = normalize_label(
            positive_label
        )

        positive_mask = (
            normalized_target == positive_value
        )

        positive_financial_values = values.loc[
            positive_mask
        ].dropna()

        result["positive_group_value"] = float(
            positive_financial_values.sum()
        )

        result["positive_group_average"] = (
            float(positive_financial_values.mean())
            if not positive_financial_values.empty
            else None
        )

        result["positive_group_records"] = len(
            positive_financial_values
        )

        result["interpretation"] = (
            "Historical financial value associated with "
            "the positive target group. This is not a "
            "forecast of future revenue loss."
        )

    return result


# =====================================
# BUSINESS RECOMMENDATIONS
# =====================================

def generate_business_recommendations(
    df,
    config=None
):
    """
    Generate general and target-aware recommendations.
    """

    if not validate_dataframe(df):
        return []

    config = config or {}

    recommendations = []

    missing_count = int(
        df.isna().sum().sum()
    )

    if missing_count > 0:

        recommendations.append(
            f"Review the {missing_count:,} missing data cells "
            "in important business columns."
        )

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        recommendations.append(
            f"Investigate {duplicate_count:,} exact duplicate "
            "records before deciding whether they should be removed."
        )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        recommendations.append(
            "Monitor important numeric indicators and investigate "
            "unusual values or changes over time."
        )

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if categorical_columns:

        recommendations.append(
            "Compare business performance across important "
            "customer or record categories."
        )

    target_column = config.get(
        "target_column"
    )

    positive_label = config.get(
        "positive_label"
    )

    if config.get("has_churn_target", False):

        target_metrics = calculate_target_metrics(
            df,
            target_column,
            positive_label
        )

        if target_metrics:

            positive_rate = target_metrics[
                "positive_rate"
            ]

            recommendations.append(
                f"Monitor the historical positive-target rate "
                f"of {positive_rate:.2f}% and investigate "
                "important segments with elevated rates."
            )

            recommendations.append(
                "Use model evaluation and additional business "
                "evidence before making customer-level decisions."
            )

    if not recommendations:

        recommendations.append(
            "Continue collecting reliable data and monitor "
            "important business indicators regularly."
        )

    return recommendations


# =====================================
# COMPLETE BUSINESS INSIGHTS
# =====================================

def generate_business_insights(
    df,
    config=None
):
    """
    Main reusable business insights function.

    Returns general analytics, optional target analytics,
    category analysis, numeric analysis, financial analysis,
    duration analysis and recommendations.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            "A valid pandas DataFrame is required."
        )

    if df.empty:
        raise ValueError(
            "The active dataset is empty."
        )

    config = config or {}

    target_column = config.get(
        "target_column"
    )

    positive_label = config.get(
        "positive_label"
    )

    financial_column = config.get(
        "financial_column"
    )

    duration_column = config.get(
        "duration_column"
    )

    category_column = config.get(
        "category_column"
    )

    excluded_columns = {
        target_column,
        config.get("id_column"),
        "_churn_flag",
        "_churn_status",
        "_positive_flag",
        "_model_target"
    }

    # Validate target configuration using actual data.

    has_target = (
        config.get("has_churn_target", False)
        and calculate_target_metrics(
            df,
            target_column,
            positive_label
        ) is not None
    )

    # General metrics

    overall = calculate_overall_performance(
        df
    )

    # Target metrics

    target_metrics = (
        calculate_target_metrics(
            df,
            target_column,
            positive_label
        )
        if has_target
        else None
    )

    # Category analysis

    category_analysis = {}

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if (
        category_column
        and category_column in df.columns
        and category_column not in categorical_columns
    ):
        categorical_columns.insert(
            0,
            category_column
        )

    categorical_columns = list(
        dict.fromkeys(categorical_columns)
    )

    for column in categorical_columns:

        if column in excluded_columns:
            continue

        category_analysis[column] = (
            calculate_category_analysis(
                df,
                column,
                target_column if has_target else None,
                positive_label if has_target else None
            )
        )

    # Numeric analysis

    numeric_analysis = {}

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    for column in numeric_columns:

        if column in excluded_columns:
            continue

        numeric_analysis[column] = (
            calculate_numeric_analysis(
                df,
                column,
                target_column if has_target else None,
                positive_label if has_target else None
            )
        )

    # Financial analysis

    financial_analysis = (
        calculate_financial_analysis(
            df,
            financial_column,
            target_column if has_target else None,
            positive_label if has_target else None
        )
        if financial_column
        else {}
    )

    # Duration analysis

    duration_analysis = (
        calculate_numeric_analysis(
            df,
            duration_column,
            target_column if has_target else None,
            positive_label if has_target else None
        )
        if duration_column
        else {}
    )

    # Recommendations

    recommendations = generate_business_recommendations(
        df,
        {
            **config,
            "has_churn_target": has_target
        }
    )

    return {
        "overall": overall,
        "target_metrics": target_metrics,
        "category_analysis": category_analysis,
        "numeric_analysis": numeric_analysis,
        "financial_analysis": financial_analysis,
        "duration_analysis": duration_analysis,
        "recommendations": recommendations
    }
