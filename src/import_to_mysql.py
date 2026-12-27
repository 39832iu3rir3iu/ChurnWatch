
import pandas as pd

from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.types import VARCHAR

from src.database import get_database_engine


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_telco_churn.csv"
)

TABLE_NAME = "customers"
ID_COLUMN = "customerID"


# =====================================
# VALIDATE DATASET
# =====================================

def validate_dataset(df):

    if df.empty:
        raise ValueError("The CSV dataset is empty.")

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{ID_COLUMN}' is missing."
        )

    df = df.copy()

    df[ID_COLUMN] = (
        df[ID_COLUMN]
        .astype("string")
        .str.strip()
    )

    if df[ID_COLUMN].isna().any():
        raise ValueError("Missing customer IDs found.")

    if df[ID_COLUMN].eq("").any():
        raise ValueError("Empty customer IDs found.")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    return df


# =====================================
# IMPORT CUSTOMERS
# =====================================

def import_customers():

    engine = None

    print("\n========== IBM TELCO MYSQL IMPORT ==========")

    try:

        # ---------------------------------
        # Load CSV
        # ---------------------------------

        print("\nLoading IBM Telco demo dataset...")

        if not CSV_PATH.exists():
            raise FileNotFoundError(
                f"CSV file not found: {CSV_PATH}"
            )

        df = pd.read_csv(CSV_PATH)

        print("Dataset loaded:", df.shape)

        df = validate_dataset(df)

        # ---------------------------------
        # Database connection
        # ---------------------------------

        engine = get_database_engine()

        if engine is None:
            raise RuntimeError(
                "Unable to create database connection."
            )

        # ---------------------------------
        # Protect existing table
        # ---------------------------------

        inspector = inspect(engine)

        if inspector.has_table(TABLE_NAME):
            raise RuntimeError(
                f"Table '{TABLE_NAME}' already exists. "
                "Import stopped to protect existing records."
            )

        print("\nImporting data into MySQL...")

        # ---------------------------------
        # Create table
        # ---------------------------------

        df.to_sql(
            name=TABLE_NAME,
            con=engine,
            if_exists="fail",
            index=False,
            chunksize=1000,
            dtype={
                ID_COLUMN: VARCHAR(100)
            }
        )

        # ---------------------------------
        # Add primary key and verify
        # ---------------------------------

        with engine.begin() as connection:

            connection.execute(
                text(
                    f"ALTER TABLE `{TABLE_NAME}` "
                    f"ADD PRIMARY KEY (`{ID_COLUMN}`)"
                )
            )

            total_records = connection.execute(
                text(
                    f"SELECT COUNT(*) FROM `{TABLE_NAME}`"
                )
            ).scalar_one()

        print("\nImport Successful!")
        print("CSV records:", len(df))
        print("Database records:", total_records)
        print("Table name:", TABLE_NAME)

        return True

    except Exception as error:

        print("\nImport Failed!")
        print("Reason:", str(error))

        # Remove a newly created incomplete table.
        # Never drop a table that existed before this import.
        if engine is not None:

            try:
                inspector = inspect(engine)

                if inspector.has_table(TABLE_NAME):
                    with engine.begin() as connection:
                        connection.execute(
                            text(
                                f"DROP TABLE `{TABLE_NAME}`"
                            )
                        )

            except Exception as cleanup_error:
                print(
                    "Cleanup warning:",
                    cleanup_error
                )

        return False

    finally:

        if engine is not None:
            engine.dispose()


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    import_customers()
