
import pandas as pd


def calculate_churn_factors(df):
    """
    Calculate churn rates across important customer attributes.
    """

    df = df.copy()

    df["Churn_Flag"] = (
        df["Churn"].astype(str).str.strip().str.lower() == "yes"
    ).astype(int)

    columns = [
        "Contract",
        "PaymentMethod",
        "InternetService",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling"
    ]

    results = []

    for column in columns:

        if column not in df.columns:
            continue

        grouped = (
            df.groupby(column, dropna=False)
            .agg(
                Customers=("Churn_Flag", "count"),
                Churned=("Churn_Flag", "sum"),
                Churn_Rate=("Churn_Flag", "mean")
            )
            .reset_index()
        )

        grouped["Churn_Rate"] *= 100
        grouped["Factor"] = column
        grouped = grouped.rename(
            columns={column: "Category"}
        )

        results.append(grouped)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)
