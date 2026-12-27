
import pandas as pd

from sqlalchemy import inspect, text

from src.data_loader import load_raw_data
from src.database import get_database_engine


# =====================================
# IBM TELCO DEMO IMPORT CONFIGURATION
# =====================================

TABLE_NAME = "customers"
BATCH_SIZE = 500

TELCO_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"
]


# =====================================
# VALIDATE DEMO DATASET
# =====================================

def validate_telco_dataset(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Loaded data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The demo dataset is empty.")

    missing_columns = [
        column
        for column in TELCO_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "This importer supports only the IBM Telco demo dataset. "
            f"Missing columns: {missing_columns}"
        )

    df = df[TELCO_COLUMNS].copy()

    df["customerID"] = (
        df["customerID"]
        .astype("string")
        .str.strip()
    )

    invalid_ids = (
        df["customerID"].isna()
        | df["customerID"].eq("")
    )

    if invalid_ids.any():
        raise ValueError(
            f"{int(invalid_ids.sum())} records have missing customer IDs."
        )

    duplicate_ids = df["customerID"].duplicated(keep=False)

    if duplicate_ids.any():
        examples = (
            df.loc[duplicate_ids, "customerID"]
            .head(5)
            .tolist()
        )

        raise ValueError(
            "Duplicate customer IDs found. "
            f"Examples: {examples}"
        )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True),
        errors="coerce"
    )

    return df


# =====================================
# IMPORT IBM TELCO DEMO CUSTOMERS
# =====================================

def import_customers():

    print("\n========== IBM TELCO DEMO IMPORT ==========")

    engine = None

    try:
        print("\nLoading demo dataset...")

        df = load_raw_data()

        df = validate_telco_dataset(df)

        print("Validated CSV records:", len(df))

        # Convert missing values to SQL NULL.
        records = (
            df.astype(object)
            .where(df.notna(), None)
            .to_dict(orient="records")
        )

        engine = get_database_engine()

        if engine is None:
            raise RuntimeError(
                "Unable to create database connection."
            )

        # Confirm that the demo table already exists.
        if not inspect(engine).has_table(TABLE_NAME):
            raise RuntimeError(
                f"Table '{TABLE_NAME}' does not exist. "
                "Create the IBM Telco demo table before importing."
            )

        # Confirm that the table has the required columns.
        existing_columns = {
            column["name"]
            for column in inspect(engine).get_columns(TABLE_NAME)
        }

        missing_table_columns = [
            column
            for column in TELCO_COLUMNS
            if column not in existing_columns
        ]

        if missing_table_columns:
            raise RuntimeError(
                "The customers table is missing required columns: "
                f"{missing_table_columns}"
            )

        column_names = ", ".join(
            f"`{column}`"
            for column in TELCO_COLUMNS
        )

        placeholders = ", ".join(
            f":{column}"
            for column in TELCO_COLUMNS
        )

        update_columns = ", ".join(
            f"`{column}` = VALUES(`{column}`)"
            for column in TELCO_COLUMNS
            if column != "customerID"
        )

        query = text(
            f"""
            INSERT INTO `{TABLE_NAME}` ({column_names})
            VALUES ({placeholders})
            ON DUPLICATE KEY UPDATE
            {update_columns}
            """
        )

        print("\nImporting records...")

        with engine.begin() as connection:

            for start in range(0, len(records), BATCH_SIZE):

                batch = records[start:start + BATCH_SIZE]

                connection.execute(query, batch)

                processed = min(
                    start + BATCH_SIZE,
                    len(records)
                )

                print(
                    f"Processed {processed} / {len(records)} records"
                )

            total_records = connection.execute(
                text(f"SELECT COUNT(*) FROM `{TABLE_NAME}`")
            ).scalar_one()

        print("\nImport completed successfully!")
        print("CSV records:", len(df))
        print("Database records:", total_records)

    except Exception as error:

        print("\nCustomer Import Failed!")
        print("Reason:", str(error))

        raise

    finally:

        if engine is not None:
            engine.dispose()


# =====================================
# SCRIPT EXECUTION
# =====================================

if __name__ == "__main__":
    import_customers()
