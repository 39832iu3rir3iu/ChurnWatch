
import pandas as pd


def clean_data(df):
    """Clean and validate customer churn data."""

    df = df.copy()

    # Remove unnecessary spaces
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Handle missing TotalCharges for zero-tenure customers
    zero_tenure_mask = (
        (df["tenure"] == 0) &
        (df["TotalCharges"].isnull())
    )

    df.loc[zero_tenure_mask, "TotalCharges"] = 0

    # Remove duplicate records
    df = df.drop_duplicates()

    return df


if __name__ == "__main__":

    file_path = "data/raw/Telco-Customer-Churn.csv"

    df = pd.read_csv(file_path)

    cleaned_df = clean_data(df)

    print("Original Shape:", df.shape)
    print("Cleaned Shape:", cleaned_df.shape)
    print("Missing Values:", cleaned_df.isnull().sum().sum())
    print("Duplicate Records:", cleaned_df.duplicated().sum())

    import os

    os.makedirs("data/processed", exist_ok=True)

    cleaned_df.to_csv(
        "data/processed/cleaned_telco_churn.csv",
        index=False
    )

    print("Cleaned dataset saved successfully!")
