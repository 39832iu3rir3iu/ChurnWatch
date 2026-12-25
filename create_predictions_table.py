from src.database import get_database_engine
from sqlalchemy import text

engine = get_database_engine()

try:
    with engine.begin() as connection:

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INT AUTO_INCREMENT PRIMARY KEY,
                customer_id VARCHAR(20) NULL,
                churn_probability DECIMAL(6,2),
                risk_category VARCHAR(20),
                model_name VARCHAR(50),
                prediction_type VARCHAR(30),
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_prediction_customer
                    FOREIGN KEY (customer_id)
                    REFERENCES customers(customerID)
            )
        """))

        tables = connection.execute(
            text("SHOW TABLES")
        ).fetchall()

    print("Table creation successful!")
    print("Available tables:", tables)

except Exception as error:
    print("Error:", error)

finally:
    engine.dispose()