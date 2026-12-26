
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text, URL
from dotenv import load_dotenv


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_setting(key, default=None):
    """Read configuration from environment variables or Streamlit Secrets."""

    value = os.getenv(key)

    if value is not None and str(value).strip():
        return value

    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def is_database_configured():
    """Check whether the required database settings are available."""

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


def get_database_engine():
    """Create and return the MySQL database engine."""

    db_user = get_setting("DB_USER")
    db_password = get_setting("DB_PASSWORD")
    db_host = get_setting("DB_HOST", "localhost")
    db_port = get_setting("DB_PORT", "3306")
    db_name = get_setting("DB_NAME")

    if not all([db_user, db_password, db_name, db_host]):
        raise ValueError(
            "Database configuration missing. "
            "Configure your local .env file or Streamlit Cloud Secrets."
        )

    try:
        db_port = int(db_port)
    except (ValueError, TypeError):
        raise ValueError("DB_PORT must be a valid number.")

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
        pool_pre_ping=True
    )


# =====================================
# TEST DATABASE CONNECTION
# =====================================

def test_connection():

    try:
        engine = get_database_engine()

        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT VERSION()")
            )
            version = result.scalar()

        print("MySQL Connection Successful!")
        print("MySQL Version:", version)

        engine.dispose()
        return True

    except Exception as error:
        print("MySQL Connection Failed:", error)
        return False


# =====================================
# LOAD CUSTOMER DATA
# =====================================

def load_customers():

    engine = get_database_engine()

    try:
        query = text("SELECT * FROM customers")

        with engine.connect() as connection:
            df = pd.read_sql_query(query, connection)

        return df

    finally:
        engine.dispose()


# =====================================
# SAVE PREDICTION TO MYSQL
# =====================================

def save_prediction(
    customer_id,
    churn_probability,
    risk_category,
    model_name,
    prediction_type
):
    """Save an ML prediction into the predictions table."""

    engine = get_database_engine()

    if customer_id is not None:
        customer_id = str(customer_id).strip() or None

    query = text("""
        INSERT INTO predictions (
            customer_id,
            churn_probability,
            risk_category,
            model_name,
            prediction_type
        )
        VALUES (
            :customer_id,
            :churn_probability,
            :risk_category,
            :model_name,
            :prediction_type
        )
    """)

    try:
        with engine.begin() as connection:
            connection.execute(
                query,
                {
                    "customer_id": customer_id,
                    "churn_probability": float(churn_probability),
                    "risk_category": str(risk_category),
                    "model_name": str(model_name),
                    "prediction_type": str(prediction_type)
                }
            )

        return True

    except Exception as error:
        print("Prediction Save Failed:", error)
        return False

    finally:
        engine.dispose()


# =====================================
# LOAD PREDICTION HISTORY
# =====================================

def load_prediction_history():

    engine = get_database_engine()

    try:
        query = text("""
            SELECT
                prediction_id,
                customer_id,
                churn_probability,
                risk_category,
                model_name,
                prediction_type,
                prediction_date
            FROM predictions
            ORDER BY prediction_date DESC
        """)

        with engine.connect() as connection:
            df = pd.read_sql_query(query, connection)

        return df

    finally:
        engine.dispose()


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":
    test_connection()
