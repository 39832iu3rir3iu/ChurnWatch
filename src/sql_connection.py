
from sqlalchemy import create_engine, URL, text
from dotenv import load_dotenv
from pathlib import Path
import os


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_db_config():
    """Read MySQL configuration from environment variables."""

    config = {
        "user": os.getenv("DB_USER"),
        "password": os.getenv("DB_PASSWORD"),
        "host": os.getenv("DB_HOST", "localhost"),
        "port": os.getenv("DB_PORT", "3306"),
        "database": os.getenv("DB_NAME")
    }

    required = ["user", "password", "database"]

    missing = [
        key for key in required
        if not config[key] or not str(config[key]).strip()
    ]

    if missing:
        raise ValueError(
            "Missing database configuration: "
            + ", ".join(missing)
        )

    try:
        config["port"] = int(config["port"])
    except (ValueError, TypeError):
        raise ValueError("DB_PORT must be a valid number.")

    return config


# =====================================
# CREATE DATABASE ENGINE
# =====================================

def get_engine():
    """Create and return a SQLAlchemy MySQL engine."""

    config = get_db_config()

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=config["user"],
        password=config["password"],
        host=config["host"],
        port=config["port"],
        database=config["database"]
    )

    return create_engine(
        connection_url,
        pool_pre_ping=True,
        pool_recycle=1800
    )


# =====================================
# TEST DATABASE CONNECTION
# =====================================

def test_db_connection():
    """Check whether MySQL connection is working."""

    engine = None

    try:
        engine = get_engine()

        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT VERSION()")
            ).scalar()

        print("Database connection successful!")
        print("MySQL Version:", result)

        return True

    except Exception as error:
        print("Database connection failed:", error)
        return False

    finally:
        if engine is not None:
            engine.dispose()


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    test_db_connection()
