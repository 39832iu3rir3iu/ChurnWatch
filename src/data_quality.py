
import pandas as pd


def analyze_data_quality(df):
    """
    Analyze dataset quality and return detailed results.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    df = df.copy()
    # Treat empty strings and whitespace-only values as missing
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    total_rows = len(df)
    total_columns = len(df.columns)
    total_cells = total_rows * total_columns

    # -------------------------------
    # 1. Missing Values
    # -------------------------------

    missing_values = df.isnull().sum()

    missing_percentage = (
        missing_values / total_rows * 100
    ).round(2)

    missing_records = df[df.isnull().any(axis=1)].copy()

    missing_count = int(missing_values.sum())

    completeness = (
        (total_cells - missing_count) / total_cells * 100
    )

    # -------------------------------
    # 2. Duplicate Analysis
    # -------------------------------

    duplicate_records = int(df.duplicated().sum())

    duplicate_data = df[
        df.duplicated(keep=False)
    ].copy()

    duplicate_customer_ids = 0
    duplicate_customer_data = pd.DataFrame()

    if "customerID" in df.columns:

        duplicate_customer_ids = int(
            df["customerID"].duplicated(keep="first").sum()
        )

        duplicate_customer_data = df[
            df["customerID"].duplicated(keep=False)
        ].copy()

    # -------------------------------
    # 3. Data Type Information
    # -------------------------------

    data_types = df.dtypes.astype(str).to_dict()

    # -------------------------------
    # 4. Numeric Validation
    # -------------------------------

    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    invalid_numeric_values = {}
    invalid_numeric_records = {}

    for column in numeric_columns:

        if column in df.columns:

            converted = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            invalid_mask = (
                df[column].notna() &
                converted.isna()
            )

            invalid_numeric_values[column] = int(
                invalid_mask.sum()
            )

            invalid_numeric_records[column] = df[
                invalid_mask
            ].copy()

    # -------------------------------
    # 5. Business Rule Validation
    # -------------------------------

    business_issues = {}
    business_issue_records = {}

    if "tenure" in df.columns:

        tenure = pd.to_numeric(
            df["tenure"],
            errors="coerce"
        )

        mask = tenure < 0

        business_issues["Negative Tenure"] = int(
            mask.sum()
        )

        business_issue_records["Negative Tenure"] = df[
            mask
        ].copy()

    if "MonthlyCharges" in df.columns:

        charges = pd.to_numeric(
            df["MonthlyCharges"],
            errors="coerce"
        )

        mask = charges < 0

        business_issues["Negative Monthly Charges"] = int(
            mask.sum()
        )

        business_issue_records[
            "Negative Monthly Charges"
        ] = df[mask].copy()

    if "Churn" in df.columns:

        valid_churn = ["Yes", "No"]

        mask = (
            df["Churn"].notna() &
            ~df["Churn"].isin(valid_churn)
        )

        business_issues["Invalid Churn Values"] = int(
            mask.sum()
        )

        business_issue_records[
            "Invalid Churn Values"
        ] = df[mask].copy()

    # -------------------------------
    # 6. Uniqueness Score
    # -------------------------------

    uniqueness = (
        (total_rows - duplicate_records) /
        total_rows * 100
    )

    # -------------------------------
    # 7. Validity Score
    # -------------------------------

    total_invalid = (
        sum(invalid_numeric_values.values()) +
        sum(business_issues.values())
    )

    validity = max(
        0,
        100 - (total_invalid / max(total_rows, 1) * 100)
    )

    # -------------------------------
    # 8. Consistency Score
    # -------------------------------

    consistency_checks = 0
    consistency_passed = 0

    if "customerID" in df.columns:

        consistency_checks += 1

        if df["customerID"].notna().all():
            consistency_passed += 1

    if "Churn" in df.columns:

        consistency_checks += 1

        if df["Churn"].dropna().isin(
            ["Yes", "No"]
        ).all():
            consistency_passed += 1

    consistency = (
        consistency_passed / consistency_checks * 100
        if consistency_checks > 0
        else 100
    )

    # -------------------------------
    # 9. Overall Quality Score
    # -------------------------------

    raw_score = (
    completeness +
    uniqueness +
    validity +
    consistency
) / 4

    import math

    quality_score =  math.floor(raw_score * 100) / 100
    

    # -------------------------------
    # 10. Return Results
    # -------------------------------

    return {

        "total_rows": total_rows,
        "total_columns": total_columns,

        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "missing_count": missing_count,
        "missing_records": missing_records,

        "duplicate_records": duplicate_records,
        "duplicate_data": duplicate_data,

        "duplicate_customer_ids": duplicate_customer_ids,
        "duplicate_customer_data": duplicate_customer_data,

        "data_types": data_types,

        "invalid_numeric_values": invalid_numeric_values,
        "invalid_numeric_records": invalid_numeric_records,

        "business_issues": business_issues,
        "business_issue_records": business_issue_records,

        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "validity": round(validity, 2),
        "consistency": round(consistency, 2),

        "quality_score": quality_score
    }
