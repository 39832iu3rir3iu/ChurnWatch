
import pandas as pd


def load_data(file_path):
    """Load the Telco Customer Churn dataset."""
    df = pd.read_csv(file_path)
    return df


if __name__ == "__main__":

    file_path = "data/raw/Telco-Customer-Churn.csv"

    df = load_data(file_path)

    print("\n========== DATASET OVERVIEW ==========")

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    # TotalCharges Investigation
    print("\n========== TOTAL CHARGES INVESTIGATION ==========")

    df["TotalCharges"] = df["TotalCharges"].str.strip()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    print("\nTotalCharges Data Type:")
    print(df["TotalCharges"].dtype)

    print("\nActual Missing Values:")
    print(df.isnull().sum())

    print("\nRows having missing TotalCharges:")
    print(df[df["TotalCharges"].isnull()])

    print("\nCustomers with zero tenure:")
    print(
        df[df["tenure"] == 0][
            ["customerID", "tenure", "TotalCharges", "Churn"]
        ]
    )
