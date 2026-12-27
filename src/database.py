
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from sqlalchemy import create_engine, text, URL, inspect
from dotenv import load_dotenv


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_setting(key, default=None):
    """Read configuration from environment or Streamlit Secrets."""

    value = os.getenv(key)

    if value is not None and str(value).strip():
        return value

    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def is_database_configured():
    """Check whether required database settings are available."""

    required_keys = [
        "DB_USER",
        "DB_PASSWORD",
        "DB_NAME"
    ]

    return all(
        get_setting(key) is not None
        and str(get_setting(key)).strip() != ""
        for key in required_keys
    )


# =====================================
# DATABASE ENGINE
# =====================================

def get_database_engine():
    """Create and return a MySQL database engine."""

    db_user = get_setting("DB_USER")
    db_password = get_setting("DB_PASSWORD")
    db_host = get_setting("DB_HOST", "localhost")
    db_port = get_setting("DB_PORT", "3306")
    db_name = get_setting("DB_NAME")

    required = {
        "DB_USER": db_user,
        "DB_PASSWORD": db_password,
        "DB_HOST": db_host,
        "DB_NAME": db_name
    }

    missing = [
        key
        for key, value in required.items()
        if value is None or not str(value).strip()
    ]

    if missing:
        raise ValueError(
            "Missing database configuration: "
            + ", ".join(missing)
        )

    try:
        db_port = int(db_port)
    except (ValueError, TypeError):
        raise ValueError(
            "DB_PORT must be a valid number."
        )

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
        database=db_name
    )

    return create_engine(
        connection_url,
        pool_pre_ping=True,
        pool_recycle=1800
    )


# =====================================
# PREDICTION TABLE SCHEMA
# =====================================

def ensure_prediction_schema(engine):
    """
    Create or upgrade the predictions table.

    Existing records are preserved.
    Missing columns and indexes are added.
    """

    inspector = inspect(engine)

    # ---------------------------------
    # Create table if it does not exist
    # ---------------------------------

    if not inspector.has_table("predictions"):

        create_query = text("""
            CREATE TABLE predictions (
                prediction_id BIGINT NOT NULL AUTO_INCREMENT,
                customer_id VARCHAR(255) NULL,
                churn_probability DECIMAL(10, 8) NULL,
                risk_category VARCHAR(50) NULL,
                model_name VARCHAR(255) NULL,
                prediction_type VARCHAR(100) NULL,
                prediction_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                dataset_key VARCHAR(64) NULL,

                PRIMARY KEY (prediction_id),
                INDEX idx_predictions_dataset_key (dataset_key),
                INDEX idx_predictions_date (prediction_date)
            )
        """)

        with engine.begin() as connection:
            connection.execute(create_query)

        return

    # ---------------------------------
    # Inspect existing columns
    # ---------------------------------

    columns = {
        column["name"]
        for column in inspector.get_columns("predictions")
    }

    # Add missing prediction ID.
    # Existing primary key columns are not modified.

    if "prediction_id" not in columns:

        with engine.begin() as connection:
            connection.execute(text("""
                ALTER TABLE predictions
                ADD COLUMN prediction_id BIGINT NOT NULL
                AUTO_INCREMENT UNIQUE
            """))

    # Add remaining missing columns.
    # New columns are nullable to preserve old records.

    missing_columns = {
        "customer_id": "VARCHAR(255) NULL",
        "churn_probability": "DECIMAL(10, 8) NULL",
        "risk_category": "VARCHAR(50) NULL",
        "model_name": "VARCHAR(255) NULL",
        "prediction_type": "VARCHAR(100) NULL",
        "prediction_date": "DATETIME NULL",
        "dataset_key": "VARCHAR(64) NULL"
    }

    for column_name, column_definition in missing_columns.items():

        if column_name not in columns:

            query = text(
                f"ALTER TABLE predictions "
                f"ADD COLUMN `{column_name}` {column_definition}"
            )

            with engine.begin() as connection:
                connection.execute(query)

    # ---------------------------------
    # Add missing indexes
    # ---------------------------------

    inspector = inspect(engine)

    indexes = {
        index["name"]
        for index in inspector.get_indexes("predictions")
    }

    if "idx_predictions_dataset_key" not in indexes:

        with engine.begin() as connection:
            connection.execute(text("""
                CREATE INDEX idx_predictions_dataset_key
                ON predictions (dataset_key)
            """))

    if "idx_predictions_date" not in indexes:

        with engine.begin() as connection:
            connection.execute(text("""
                CREATE INDEX idx_predictions_date
                ON predictions (prediction_date)
            """))


# =====================================
# TEST DATABASE CONNECTION
# =====================================

def test_connection():
    """Test MySQL connectivity."""

    engine = None

    try:
        engine = get_database_engine()

        with engine.connect() as connection:

            version = connection.execute(
                text("SELECT VERSION()")
            ).scalar()

        print("MySQL Connection Successful!")
        print("MySQL Version:", version)

        return True

    except Exception as error:

        print("MySQL Connection Failed:", error)

        return False

    finally:

        if engine is not None:
            engine.dispose()


# =====================================
# LOAD IBM DEMO CUSTOMERS
# =====================================

def load_customers():
    """
    Load the IBM Telco demo customers table.

    Universal CSV datasets are handled by dataset_manager.py.
    """

    engine = get_database_engine()

    try:

        with engine.connect() as connection:

            df = pd.read_sql_query(
                text("SELECT * FROM customers"),
                connection
            )

        return df

    finally:
        engine.dispose()


# =====================================
# SAVE PREDICTION
# =====================================

def save_prediction(
    customer_id,
    churn_probability,
    risk_category,
    model_name,
    prediction_type,
    dataset_key=None
):
    """Save a prediction with its dataset identity."""

    engine = None

    try:

        engine = get_database_engine()

        ensure_prediction_schema(engine)

        if customer_id is not None:

            customer_id = str(customer_id).strip() or None

        probability = float(churn_probability)

        if not 0 <= probability <= 1:
            raise ValueError(
                "Prediction probability must be between 0 and 1."
            )

        if dataset_key is not None:

            dataset_key = str(dataset_key).strip()

            if not dataset_key:
                raise ValueError(
                    "Dataset key cannot be empty."
                )

        query = text("""
            INSERT INTO predictions (
                customer_id,
                churn_probability,
                risk_category,
                model_name,
                prediction_type,
                prediction_date,
                dataset_key
            )
            VALUES (
                :customer_id,
                :churn_probability,
                :risk_category,
                :model_name,
                :prediction_type,
                CURRENT_TIMESTAMP,
                :dataset_key
            )
        """)

        parameters = {
            "customer_id": customer_id,
            "churn_probability": probability,
            "risk_category": str(risk_category),
            "model_name": str(model_name),
            "prediction_type": str(prediction_type),
            "dataset_key": dataset_key
        }

        with engine.begin() as connection:
            connection.execute(query, parameters)

        return True

    except Exception as error:

        print("Prediction Save Failed:", error)

        return False

    finally:

        if engine is not None:
            engine.dispose()


# =====================================
# LOAD PREDICTION HISTORY
# =====================================

def load_prediction_history(dataset_key=None):
    """
    Load prediction history.

    With dataset_key:
        Return only that dataset's predictions.

    Without dataset_key:
        Return all prediction records.
    """

    engine = None

    try:

        engine = get_database_engine()

        ensure_prediction_schema(engine)

        base_query = """
            SELECT
                prediction_id,
                customer_id,
                churn_probability,
                risk_category,
                model_name,
                prediction_type,
                prediction_date,
                dataset_key
            FROM predictions
        """

        if dataset_key is not None:

            query = text(
                base_query
                + """
                WHERE dataset_key = :dataset_key
                ORDER BY prediction_date DESC
                """
            )

            parameters = {
                "dataset_key": str(dataset_key)
            }

        else:

            query = text(
                base_query
                + """
                ORDER BY prediction_date DESC
                """
            )

            parameters = {}

        with engine.connect() as connection:

            df = pd.read_sql_query(
                query,
                connection,
                params=parameters
            )

        return df

    finally:

        if engine is not None:
            engine.dispose()


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":
    test_connection()
