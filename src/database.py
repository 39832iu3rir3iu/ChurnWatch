
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text, URL
from dotenv import load_dotenv


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_NAME = os.getenv("DB_NAME")

if not all([DB_USER, DB_PASSWORD, DB_NAME]):
    raise ValueError(
        "Database credentials missing. Check your .env file."
    )


# =====================================
# MYSQL ENGINE
# =====================================

connection_url = URL.create(
    drivername="mysql+pymysql",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)

engine = create_engine(
    connection_url,
    pool_pre_ping=True
)


# =====================================
# TEST DATABASE CONNECTION
# =====================================

def test_connection():

    try:
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT VERSION()")
            )

            version = result.scalar()

        print("MySQL Connection Successful!")
        print("MySQL Version:", version)

        return True

    except Exception as error:

        print("MySQL Connection Failed!")
        print("Error:", error)

        return False


# =====================================
# LOAD CUSTOMER DATA
# =====================================

def load_customers():

    query = text("SELECT * FROM customers")

    with engine.connect() as connection:

        df = pd.read_sql_query(
            query,
            connection
        )

    return df


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":
    test_connection()
