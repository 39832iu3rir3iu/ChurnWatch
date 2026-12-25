
import pandas as pd
from sqlalchemy import text

from src.data_loader import load_raw_data
from src.database import get_database_engine


def import_customers():

    print("Loading customer dataset...")

    df = load_raw_data()

    print("CSV Records:", len(df))

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Convert missing values to None
    df = df.astype(object).where(pd.notna(df), None)

    columns = [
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

    column_names = ", ".join(
        f"`{col}`" for col in columns
    )

    placeholders = ", ".join(
        f":{col}" for col in columns
    )

    update_columns = ", ".join(
        f"`{col}` = VALUES(`{col}`)"
        for col in columns
        if col != "customerID"
    )

    query = text(f"""
        INSERT INTO customers ({column_names})
        VALUES ({placeholders})
        ON DUPLICATE KEY UPDATE
        {update_columns}
    """)

    engine = get_database_engine()

    try:
        records = []

        for row in df[columns].to_dict(orient="records"):

            clean_row = {}

            for key, value in row.items():
                if hasattr(value, "item"):
                    value = value.item()

                clean_row[key] = value

            records.append(clean_row)

        # Import records in batches
        with engine.begin() as connection:

            batch_size = 500

            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]

                connection.execute(query, batch)

            result = connection.execute(
                text("SELECT COUNT(*) FROM customers")
            )

            total_records = result.scalar()

        print("\nCustomer Import Successful!")
        print("CSV Records:", len(df))
        print("Database Records:", total_records)

    except Exception as error:

        print("\nCustomer Import Failed!")
        print("Error:", error)

    finally:
        engine.dispose()


if __name__ == "__main__":
    import_customers()
