
import pandas as pd
from pathlib import Path
from sqlalchemy import text
from sqlalchemy.types import VARCHAR

from database import engine

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Cleaned dataset path
CSV_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco_churn.csv"


def import_customers():

    print("Loading cleaned dataset...")

    if not CSV_PATH.exists():
        print("Error: Cleaned CSV file not found!")
        print("Expected location:", CSV_PATH)
        return

    df = pd.read_csv(CSV_PATH)

    print("Dataset loaded:", df.shape)

    # Validate customer ID
    if "customerID" not in df.columns:
        print("Error: customerID column missing!")
        return

    df["customerID"] = df["customerID"].astype(str).str.strip()

    if df["customerID"].isna().any() or df["customerID"].eq("").any():
        print("Error: Missing customer IDs found!")
        return

    if df["customerID"].duplicated().any():
        print("Error: Duplicate customer IDs found!")
        return

    try:
        print("Importing data into MySQL...")

        df.to_sql(
            name="customers",
            con=engine,
            if_exists="replace",
            index=False,
            chunksize=1000,
            dtype={"customerID": VARCHAR(20)}
        )

        # Add primary key
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE customers "
                    "ADD PRIMARY KEY (customerID)"
                )
            )

            result = connection.execute(
                text("SELECT COUNT(*) FROM customers")
            )

            total_records = result.scalar()

        print("\nImport Successful!")
        print("Total customer records:", total_records)
        print("Table name: customers")
        print("Database: churnwatch_db")

    except Exception as error:
        print("Import Failed!")
        print("Error:", error)


if __name__ == "__main__":
    import_customers()
