
import pandas as pd
import os

from data_loader import load_data


def clean_data(df):

    # Create a copy of original dataset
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

    # Load original dataset
    df = load_data(file_path)

    # Clean dataset
    cleaned_df = clean_data(df)

    # Create processed directory
    os.makedirs("data/processed", exist_ok=True)

    # Save cleaned dataset
    output_path = "data/processed/cleaned_telco_churn.csv"

    cleaned_df.to_csv(output_path, index=False)

    print("\n========== DATA CLEANING SUMMARY ==========")

    print("Original Dataset Shape:", df.shape)

    print("Cleaned Dataset Shape:", cleaned_df.shape)

    print("\nTotalCharges Data Type:")
    print(cleaned_df["TotalCharges"].dtype)

    print("\nMissing Values After Cleaning:")
    print(cleaned_df.isnull().sum())

    print("\nDuplicate Records After Cleaning:")
    print(cleaned_df.duplicated().sum())

    print("\nCleaned Dataset Saved Successfully!")
    print("File Location:", output_path)
