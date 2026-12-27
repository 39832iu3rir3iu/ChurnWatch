
from pathlib import Path
import pandas as pd

from src.data_cleaning import clean_data


# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CSV_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "Telco-Customer-Churn.csv"
)

SUPPORTED_ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "cp1252",
    "latin1"
]


# =====================================
# COMMON DATA VALIDATION AND CLEANING
# =====================================

def prepare_dataset(df):
    """
    Validate and safely prepare any tabular dataset.

    No fixed industry-specific column names are required.
    Duplicate records are preserved.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset contains no records."
        )

    df = df.copy()

    # Clean column names.
    df.columns = (
        df.columns.astype(str)
        .str.strip()
    )

    # Check duplicate column names.
    if df.columns.duplicated().any():

        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate column names found: {duplicates}"
        )

    if any(not column for column in df.columns):
        raise ValueError(
            "Dataset contains an empty column name."
        )

    # Normalize blank strings before removing empty rows/columns.
    df = df.replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

    # Remove completely empty rows and columns only.
    df = df.dropna(
        how="all"
    )

    df = df.dropna(
        axis=1,
        how="all"
    )

    if df.empty or len(df.columns) == 0:
        raise ValueError(
            "Dataset contains no usable records or columns."
        )

    # Apply schema-independent cleaning.
    df = clean_data(
        df,
        remove_exact_duplicates=False
    )

    if df.empty:
        raise ValueError(
            "No usable records found after cleaning."
        )

    return df.reset_index(drop=True)


# =====================================
# CSV READER
# =====================================

def read_csv_file(file_path):
    """
    Read CSV files and uploaded file objects
    with common encoding support.
    """

    if file_path is None:
        raise ValueError(
            "A CSV file path or uploaded file is required."
        )

    is_file_object = (
        hasattr(file_path, "read")
        and hasattr(file_path, "seek")
    )

    if is_file_object:
        source = file_path
    else:
        source = Path(file_path)

        if not source.exists():
            raise FileNotFoundError(
                f"CSV file not found: {source}"
            )

    last_error = None

    for encoding in SUPPORTED_ENCODINGS:

        try:
            # Important: reset uploaded file before every attempt.
            if is_file_object:
                source.seek(0)

            df = pd.read_csv(
                source,
                encoding=encoding
            )

            if df.empty:
                raise ValueError(
                    "CSV file contains no records."
                )

            return df

        except UnicodeDecodeError as error:
            last_error = error
            continue

        except pd.errors.EmptyDataError as error:
            raise ValueError(
                "CSV file is empty or has no readable header."
            ) from error

        except pd.errors.ParserError as error:
            raise ValueError(
                f"Unable to parse CSV file: {error}"
            ) from error

        except ValueError:
            raise

        except Exception as error:
            raise ValueError(
                f"Unable to read CSV file: {error}"
            ) from error

    raise ValueError(
        "Unable to decode CSV using supported encodings. "
        f"Last error: {last_error}"
    )


# =====================================
# LOAD ORIGINAL DATA
# =====================================

def load_raw_data(file_path=None):
    """
    Load original CSV without applying cleaning.
    """

    csv_path = (
        Path(file_path)
        if file_path is not None
        else DEFAULT_CSV_PATH
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    return read_csv_file(csv_path)


# =====================================
# LOAD CSV OR MYSQL DATA
# =====================================

def load_data(file_path=None, source="csv"):
    """
    Load data from CSV or MySQL.

    Applies common cleaning while preserving
    potentially valid duplicate records.
    """

    source = str(source).strip().lower()

    if source == "mysql":

        from src.database import load_customers

        df = load_customers()

        if df is None or not isinstance(df, pd.DataFrame):
            raise ValueError(
                "MySQL did not return a valid DataFrame."
            )

    elif source == "csv":

        csv_path = (
            Path(file_path)
            if file_path is not None
            else DEFAULT_CSV_PATH
        )

        df = read_csv_file(csv_path)

    else:
        raise ValueError(
            "Invalid source. Choose 'csv' or 'mysql'."
        )

    return prepare_dataset(df)


# =====================================
# LOAD USER-UPLOADED CSV
# =====================================

def load_uploaded_data(uploaded_file):
    """
    Load and prepare a CSV uploaded through Streamlit.
    """

    if uploaded_file is None:
        raise ValueError(
            "Please upload a CSV file."
        )

    try:

        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        df = read_csv_file(
            uploaded_file
        )

        return prepare_dataset(df)

    except Exception as error:

        raise ValueError(
            f"Unable to process uploaded CSV: {error}"
        ) from error


# =====================================
# DATASET INFORMATION
# =====================================

def get_dataset_info(df):
    """
    Generate general information for any dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Cannot generate information for an empty dataset."
        )

    numeric_columns = (
        df.select_dtypes(
            include="number"
        ).columns.tolist()
    )

    categorical_columns = (
        df.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()
    )

    return {

        "total_records": len(df),

        "total_columns": len(df.columns),

        "missing_values": int(
            df.isna().sum().sum()
        ),

        "duplicate_records": int(
            df.duplicated().sum()
        ),

        "columns": list(df.columns),

        "numerical_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "data_types": (
            df.dtypes.astype(str).to_dict()
        )
    }


# =====================================
# STANDALONE EXECUTION
# =====================================

if __name__ == "__main__":

    print("\nLoading default dataset...")

    try:

        raw_df = load_raw_data()

        print(
            "Original Shape:",
            raw_df.shape
        )

        cleaned_df = prepare_dataset(
            raw_df
        )

        print(
            "Prepared Shape:",
            cleaned_df.shape
        )

        print(
            "Missing Values:",
            cleaned_df.isna().sum().sum()
        )

        print(
            "Duplicate Records:",
            cleaned_df.duplicated().sum()
        )

        print("\nDataset Information:")

        print(
            get_dataset_info(cleaned_df)
        )

    except Exception as error:

        print(
            f"Data loading failed: {error}"
        )
