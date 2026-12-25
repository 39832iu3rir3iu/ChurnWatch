
from pathlib import Path
import pandas as pd

from src.data_cleaning import clean_data


BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CSV_PATH = (
    BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
)


def load_data(file_path=None, source="csv"):
    """
    Load customer data from CSV or MySQL,
    clean it and return the dataset.
    """

    if source == "mysql":

        # Import only when MySQL is actually requested
        from src.database import load_customers

        df = load_customers()

    elif source == "csv":

        csv_path = (
            Path(file_path)
            if file_path is not None
            else DEFAULT_CSV_PATH
        )

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Customer CSV file not found: {csv_path}"
            )

        df = pd.read_csv(csv_path)

    else:
        raise ValueError(
            "Invalid source. Choose 'mysql' or 'csv'."
        )

    if df.empty:
        raise ValueError("No customer data found.")

    df = clean_data(df)

    return df
