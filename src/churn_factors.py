
import pandas as pd


def calculate_churn_factors(
    df,
    target_column,
    positive_label,
    categorical_columns=None
):
    """
    Calculate positive-target rates across categorical attributes.

    Works with datasets from different industries, including:
    - Telecom
    - Banking
    - E-commerce
    - SaaS
    - Insurance
    - Education

    Parameters
    ----------
    df : pandas.DataFrame
        Active dataset.

    target_column : str
        Column containing the binary target.

    positive_label : str
        Value representing the positive class, such as:
        Yes, Churned, Attrited, Dropped Out, etc.

    categorical_columns : list, optional
        Columns to analyze. If not supplied, suitable categorical
        and low-cardinality numeric columns are detected.

    Returns
    -------
    pandas.DataFrame
        Factor-wise category counts and positive-target rates.
    """

    # =====================================
    # VALIDATE INPUT
    # =====================================

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("A valid pandas DataFrame is required.")

    if df.empty:
        return pd.DataFrame()

    if not target_column:
        raise ValueError("Target column is required.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if positive_label is None:
        raise ValueError("Positive target label is required.")

    data = df.copy()

    # =====================================
    # NORMALIZE TARGET LABELS
    # =====================================

    def normalize_label(value):

        if pd.isna(value):
            return None

        return str(value).strip().casefold()

    positive_value = normalize_label(positive_label)

    if positive_value is None:
        raise ValueError("Positive target label cannot be empty.")

    normalized_target = data[target_column].map(
        normalize_label
    )

    valid_target = normalized_target.notna()

    data = data.loc[valid_target].copy()

    normalized_target = normalized_target.loc[valid_target]

    if data.empty:
        return pd.DataFrame()

    unique_classes = normalized_target.unique().tolist()

    if len(unique_classes) != 2:
        raise ValueError(
            "Factor analysis requires exactly two target classes. "
            f"Found: {unique_classes}"
        )

    if positive_value not in unique_classes:
        raise ValueError(
            f"Positive label '{positive_label}' was not found "
            "in the target column."
        )

    # 1 = positive target, 0 = negative target
    data["_factor_positive_flag"] = (
        normalized_target == positive_value
    ).astype(int)

    # =====================================
    # DETECT CATEGORICAL COLUMNS
    # =====================================

    excluded_columns = {
        target_column,
        "_factor_positive_flag",
        "_churn_flag",
        "_churn_status"
    }

    if categorical_columns is None:

        categorical_columns = []

        # Text, category and Boolean columns
        detected = data.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        categorical_columns.extend(detected)

        # Low-cardinality numeric columns
        numeric_columns = data.select_dtypes(
            include=["number"]
        ).columns.tolist()

        for column in numeric_columns:

            if column in excluded_columns:
                continue

            unique_count = data[column].nunique(
                dropna=True
            )

            if 2 <= unique_count <= 15:
                categorical_columns.append(column)

    # Remove duplicates and excluded columns
    categorical_columns = list(
        dict.fromkeys(categorical_columns)
    )

    categorical_columns = [
        column
        for column in categorical_columns
        if column in data.columns
        and column not in excluded_columns
    ]

    # =====================================
    # CALCULATE FACTOR-WISE METRICS
    # =====================================

    results = []

    for column in categorical_columns:

        # Avoid analyzing columns with only one category
        if data[column].nunique(dropna=False) < 2:
            continue

        grouped = (
            data.groupby(
                column,
                dropna=False,
                observed=False
            )
            .agg(
                Customers=("_factor_positive_flag", "count"),
                Churned=("_factor_positive_flag", "sum"),
                Churn_Rate=("_factor_positive_flag", "mean")
            )
            .reset_index()
        )

        if grouped.empty:
            continue

        grouped["Churn_Rate"] = (
            grouped["Churn_Rate"] * 100
        )

        grouped["Factor"] = column

        grouped = grouped.rename(
            columns={
                column: "Category"
            }
        )

        # Display missing values clearly
        grouped["Category"] = grouped["Category"].apply(
            lambda value: (
                "Missing"
                if pd.isna(value)
                else str(value)
            )
        )

        # Keep a consistent output structure
        grouped = grouped[
            [
                "Factor",
                "Category",
                "Customers",
                "Churned",
                "Churn_Rate"
            ]
        ]

        results.append(grouped)

    # =====================================
    # FINAL RESULT
    # =====================================

    if not results:
        return pd.DataFrame(
            columns=[
                "Factor",
                "Category",
                "Customers",
                "Churned",
                "Churn_Rate"
            ]
        )

    final_df = pd.concat(
        results,
        ignore_index=True
    )

    final_df["Customers"] = (
        final_df["Customers"].astype(int)
    )

    final_df["Churned"] = (
        final_df["Churned"].astype(int)
    )

    final_df["Churn_Rate"] = (
        final_df["Churn_Rate"].round(2)
    )

    return final_df
