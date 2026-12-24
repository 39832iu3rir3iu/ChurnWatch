
import pandas as pd


def analyze_data_quality(df):
    """
    Analyze dataset quality and return a summary.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    total_rows = len(df)
    total_columns = len(df.columns)

    # Missing values
    missing_values = df.isnull().sum()

    # Duplicate records
    duplicate_records = int(df.duplicated().sum())

    # Duplicate customer IDs
    duplicate_customer_ids = 0

    if "customerID" in df.columns:
        duplicate_customer_ids = int(
            df["customerID"].duplicated().sum()
        )

    # Data types
    data_types = df.dtypes.astype(str).to_dict()

    # Missing value percentage
    missing_percentage = (
        df.isnull().sum() / total_rows * 100
    ).round(2)

    # Numeric column validation
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    invalid_numeric_values = {}

    for column in numeric_columns:
        invalid_numeric_values[column] = int(
            (~df[column].apply(
                lambda x: pd.isna(x) or isinstance(
                    x, (int, float)
                )
            )).sum()
        )

    # Business rule checks
    business_issues = {}

    if "tenure" in df.columns:
        tenure = pd.to_numeric(
            df["tenure"], errors="coerce"
        )

        business_issues["Negative Tenure"] = int(
            (tenure < 0).sum()
        )

    if "MonthlyCharges" in df.columns:
        charges = pd.to_numeric(
            df["MonthlyCharges"], errors="coerce"
        )

        business_issues["Negative Monthly Charges"] = int(
            (charges < 0).sum()
        )

    if "Churn" in df.columns:
        valid_churn = ["Yes", "No"]

        business_issues["Invalid Churn Values"] = int(
            (~df["Churn"].isin(valid_churn)).sum()
        )

    # Overall completeness
    total_cells = total_rows * total_columns

    missing_count = int(df.isnull().sum().sum())

    completeness = (
        (total_cells - missing_count) / total_cells * 100
    )

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "duplicate_records": duplicate_records,
        "duplicate_customer_ids": duplicate_customer_ids,
        "data_types": data_types,
        "business_issues": business_issues,
        "completeness": round(completeness, 2)
    }
