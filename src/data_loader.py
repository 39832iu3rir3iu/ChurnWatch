
import pandas as pd

from src.database import load_customers
from src.data_cleaning import clean_data


def load_data(file_path=None, source="mysql"):
    """
    Load customer data from MySQL or CSV,
    then clean and return the dataset.
    """

    if source == "mysql":
        df = load_customers()

    elif source == "csv":
        if file_path is None:
            raise ValueError("CSV file path is required.")

        df = pd.read_csv(file_path)

    else:
        raise ValueError(
            "Invalid source. Choose 'mysql' or 'csv'."
        )

    if df.empty:
        raise ValueError("No customer data found.")

    df = clean_data(df)

    return df
