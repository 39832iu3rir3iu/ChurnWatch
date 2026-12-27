
"""
ChurnWatch - Application Configuration
"""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Dataset configuration
DEFAULT_DATASET_NAME = "IBM Telco"
DEFAULT_DATASET_FILE = RAW_DATA_DIR / "Telco-Customer-Churn.csv"

# Model configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Prediction configuration
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.70

# Application configuration
APP_NAME = "ChurnWatch"
APP_VERSION = "1.0.0"

# Supported file formats
SUPPORTED_DATASET_FORMATS = [".csv"]

# Internal columns (not business features)
INTERNAL_COLUMNS = [
    "_churn_flag",
    "_churn_status"
]
