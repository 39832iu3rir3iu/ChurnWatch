
import math
import pandas as pd


def analyze_data_quality(
    df,
    id_column=None,
    target_column=None,
    positive_label=None,
    financial_column=None,
    duration_column=None
):
    """
    Analyze data quality for datasets across different industries.

    Parameters
    ----------
    df : pandas.DataFrame
        Active dataset.

    id_column : str, optional
        Configured unique record/customer identifier.

    target_column : str, optional
        Configured binary target column.

    positive_label : str, optional
        Confirmed positive target class.

    financial_column : str, optional
        Explicitly mapped financial column.

    duration_column : str, optional
        Explicitly mapped duration column.

    Returns
    -------
    dict
        Detailed data quality metrics and affected records.
    """

    # =====================================
    # VALIDATE INPUT
    # =====================================

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(
            "A valid pandas DataFrame is required."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    df = df.copy()

    if df.columns.duplicated().any():
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    total_rows = len(df)

    total_columns = len(df.columns)

    total_cells = (
        total_rows * total_columns
    )

    # =====================================
    # NORMALIZE EMPTY VALUES
    # =====================================

    df = df.replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

    # =====================================
    # 1. MISSING VALUE ANALYSIS
    # =====================================

    missing_values = df.isna().sum()

    missing_percentage = (
        missing_values / total_rows * 100
    ).round(2)

    missing_records = df[
        df.isna().any(axis=1)
    ].copy()

    missing_count = int(
        missing_values.sum()
    )

    completeness = (
        (total_cells - missing_count) / total_cells * 100
        if total_cells
        else 0
    )

    # =====================================
    # 2. DUPLICATE ANALYSIS
    # =====================================

    duplicate_records = int(
        df.duplicated().sum()
    )

    duplicate_data = df[
        df.duplicated(keep=False)
    ].copy()

    duplicate_ids = 0

    duplicate_id_data = pd.DataFrame()

    if id_column and id_column in df.columns:

        valid_ids = df[id_column].notna()

        duplicate_id_mask = (
            df.loc[valid_ids, id_column]
            .duplicated(keep="first")
        )

        duplicate_ids = int(
            duplicate_id_mask.sum()
        )

        duplicate_id_values = (
            df.loc[valid_ids, id_column]
            .loc[duplicate_id_mask]
        )

        duplicate_id_data = df[
            valid_ids
            & df[id_column].isin(
                duplicate_id_values
            )
        ].copy()

    # =====================================
    # 3. DATA TYPE INFORMATION
    # =====================================

    data_types = (
        df.dtypes.astype(str).to_dict()
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    # =====================================
    # 4. NUMERIC VALIDATION
    # =====================================

    invalid_numeric_values = {}

    invalid_numeric_records = {}

    numeric_validation_columns = []

    # Validate columns already stored as numeric.
    numeric_validation_columns.extend(
        numeric_columns
    )

    # Also inspect text columns that appear numeric.
    for column in categorical_columns:

        non_null = df[column].dropna()

        if non_null.empty:
            continue

        converted = pd.to_numeric(
            non_null,
            errors="coerce"
        )

        numeric_like_ratio = (
            converted.notna().mean()
        )

        if numeric_like_ratio >= 0.80:
            numeric_validation_columns.append(
                column
            )

    numeric_validation_columns = list(
        dict.fromkeys(
            numeric_validation_columns
        )
    )

    for column in numeric_validation_columns:

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid_mask = (
            df[column].notna()
            & converted.isna()
        )

        invalid_count = int(
            invalid_mask.sum()
        )

        if invalid_count > 0:

            invalid_numeric_values[column] = (
                invalid_count
            )

            invalid_numeric_records[column] = df[
                invalid_mask
            ].copy()

    # =====================================
    # 5. MAPPED BUSINESS RULE VALIDATION
    # =====================================

    business_issues = {}

    business_issue_records = {}

    # Duration should not be negative.
    if duration_column and duration_column in df.columns:

        duration = pd.to_numeric(
            df[duration_column],
            errors="coerce"
        )

        negative_mask = (
            duration.notna()
            & (duration < 0)
        )

        issue_name = (
            f"Negative Values in {duration_column}"
        )

        business_issues[issue_name] = int(
            negative_mask.sum()
        )

        business_issue_records[issue_name] = df[
            negative_mask
        ].copy()

    # Financial values are not normally expected to be negative
    # in this generic rule. However, refunds, credits and balances
    # can legitimately be negative in some domains. Treat this
    # only as a review flag, not an automatic invalid value.
    if financial_column and financial_column in df.columns:

        financial = pd.to_numeric(
            df[financial_column],
            errors="coerce"
        )

        negative_mask = (
            financial.notna()
            & (financial < 0)
        )

        issue_name = (
            f"Negative Values in {financial_column} (Review)"
        )

        business_issues[issue_name] = int(
            negative_mask.sum()
        )

        business_issue_records[issue_name] = df[
            negative_mask
        ].copy()

    # =====================================
    # 6. TARGET VALIDATION
    # =====================================

    target_validation = {}

    if target_column and target_column in df.columns:

        def normalize_label(value):

            if pd.isna(value):
                return None

            return str(value).strip().casefold()

        normalized_target = df[
            target_column
        ].map(normalize_label)

        target_classes = (
            normalized_target.dropna()
            .unique()
            .tolist()
        )

        target_validation = {
            "column": target_column,
            "unique_values": target_classes,
            "unique_class_count": len(target_classes),
            "positive_label": positive_label,
            "is_binary": len(target_classes) == 2
        }

        if positive_label is not None:

            normalized_positive = normalize_label(
                positive_label
            )

            invalid_positive_label = (
                normalized_positive not in target_classes
            )

            target_validation[
                "positive_label_valid"
            ] = not invalid_positive_label

        if len(target_classes) != 2:

            issue_name = (
                f"Target Does Not Have Two Classes: {target_column}"
            )

            business_issues[issue_name] = 1

            business_issue_records[issue_name] = (
                df.iloc[0:0].copy()
            )

        elif (
            positive_label is not None
            and normalize_label(positive_label) not in target_classes
        ):

            issue_name = (
                f"Configured Positive Label Not Found: {target_column}"
            )

            business_issues[issue_name] = 1

            business_issue_records[issue_name] = (
                df.iloc[0:0].copy()
            )

    # =====================================
    # 7. UNIQUENESS SCORE
    # =====================================

    uniqueness = (
        (total_rows - duplicate_records)
        / total_rows * 100
    )

    # =====================================
    # 8. VALIDITY SCORE
    # =====================================

    invalid_numeric_count = sum(
        invalid_numeric_values.values()
    )

    business_issue_count = sum(
        business_issues.values()
    )

    total_invalid = (
        invalid_numeric_count
        + business_issue_count
    )

    validity = max(
        0,
        100 - (
            total_invalid
            / max(total_rows, 1)
            * 100
        )
    )

    # =====================================
    # 9. CONSISTENCY SCORE
    # =====================================

    consistency_checks = 0

    consistency_passed = 0

    # Check mapped ID completeness.
    if id_column and id_column in df.columns:

        consistency_checks += 1

        if df[id_column].notna().all():
            consistency_passed += 1

    # Check mapped target class validity.
    if target_column and target_column in df.columns:

        consistency_checks += 1

        if target_validation.get(
            "is_binary",
            False
        ):

            if (
                positive_label is None
                or target_validation.get(
                    "positive_label_valid",
                    False
                )
            ):
                consistency_passed += 1

    # Check numeric columns for invalid values.
    if numeric_validation_columns:

        consistency_checks += 1

        if invalid_numeric_count == 0:
            consistency_passed += 1

    consistency = (
        consistency_passed / consistency_checks * 100
        if consistency_checks
        else 100
    )

    # =====================================
    # 10. OVERALL QUALITY SCORE
    # =====================================

    raw_score = (
        completeness
        + uniqueness
        + validity
        + consistency
    ) / 4

    quality_score = math.floor(
        raw_score * 100
    ) / 100

    # =====================================
    # 11. RETURN RESULTS
    # =====================================

    return {

        "total_rows": total_rows,

        "total_columns": total_columns,

        "missing_values": missing_values,

        "missing_percentage": missing_percentage,

        "missing_count": missing_count,

        "missing_records": missing_records,

        "duplicate_records": duplicate_records,

        "duplicate_data": duplicate_data,

        # Backward-compatible keys
        "duplicate_customer_ids": duplicate_ids,

        "duplicate_customer_data": duplicate_id_data,

        # Generic ID keys
        "duplicate_ids": duplicate_ids,

        "duplicate_id_data": duplicate_id_data,

        "id_column": id_column,

        "data_types": data_types,

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "invalid_numeric_values": invalid_numeric_values,

        "invalid_numeric_records": invalid_numeric_records,

        "business_issues": business_issues,

        "business_issue_records": business_issue_records,

        "target_validation": target_validation,

        "completeness": round(completeness, 2),

        "uniqueness": round(uniqueness, 2),

        "validity": round(validity, 2),

        "consistency": round(consistency, 2),

        "quality_score": quality_score
    }
