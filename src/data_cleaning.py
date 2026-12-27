
import pandas as pd


def clean_data(
    df,
    remove_exact_duplicates=False,
    convert_numeric_columns=None
):
    """
    Perform safe, schema-independent dataset cleaning.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.

    remove_exact_duplicates : bool
        If True, remove exact duplicate rows.
        Default False to preserve potentially valid transactions.

    convert_numeric_columns : list, optional
        Explicitly supplied columns to convert into numeric values.

    Returns
    -------
    pandas.DataFrame
        Cleaned copy of the dataset.
    """

    # =====================================
    # VALIDATE INPUT
    # =====================================

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "No data found in the dataset."
        )

    cleaned_df = df.copy()

    original_row_count = len(cleaned_df)

    # =====================================
    # CLEAN COLUMN NAMES
    # =====================================

    cleaned_df.columns = (
        cleaned_df.columns
        .astype(str)
        .str.strip()
    )

    if cleaned_df.columns.duplicated().any():

        duplicate_columns = (
            cleaned_df.columns[
                cleaned_df.columns.duplicated()
            ].tolist()
        )

        raise ValueError(
            "Duplicate column names found after trimming: "
            f"{duplicate_columns}"
        )

    if any(
        not column
        for column in cleaned_df.columns
    ):

        raise ValueError(
            "Dataset contains an empty column name."
        )

    # =====================================
    # NORMALIZE EMPTY VALUES
    # =====================================

    cleaned_df = cleaned_df.replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

    # =====================================
    # TRIM TEXT VALUES
    # =====================================

    text_columns = cleaned_df.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    for column in text_columns:

        cleaned_df[column] = (
            cleaned_df[column]
            .map(
                lambda value: (
                    value.strip()
                    if isinstance(value, str)
                    else value
                )
            )
        )

    # =====================================
    # OPTIONAL NUMERIC CONVERSION
    # =====================================

    if convert_numeric_columns is not None:

        if not isinstance(
            convert_numeric_columns,
            (list, tuple, set)
        ):

            raise TypeError(
                "convert_numeric_columns must be a list, tuple or set."
            )

        for column in convert_numeric_columns:

            if column not in cleaned_df.columns:

                raise ValueError(
                    f"Column '{column}' does not exist."
                )

            cleaned_df[column] = pd.to_numeric(
                cleaned_df[column],
                errors="coerce"
            )

    # =====================================
    # OPTIONAL DUPLICATE REMOVAL
    # =====================================

    duplicates_removed = 0

    if remove_exact_duplicates:

        duplicates_removed = int(
            cleaned_df.duplicated().sum()
        )

        cleaned_df = cleaned_df.drop_duplicates()

    # =====================================
    # FINAL VALIDATION
    # =====================================

    cleaned_df = cleaned_df.reset_index(
        drop=True
    )

    if cleaned_df.empty:

        raise ValueError(
            "No records remain after cleaning."
        )

    # Store processing information in DataFrame attrs.
    cleaned_df.attrs["cleaning_summary"] = {
        "original_rows": original_row_count,
        "final_rows": len(cleaned_df),
        "duplicates_removed": duplicates_removed,
        "rows_preserved": (
            len(cleaned_df) == original_row_count
            if not remove_exact_duplicates
            else None
        ),
        "missing_values": int(
            cleaned_df.isna().sum().sum()
        ),
        "columns": len(cleaned_df.columns)
    }

    return cleaned_df


# =====================================
# OPTIONAL STANDALONE EXECUTION
# =====================================

if __name__ == "__main__":

    from src.data_loader import load_raw_data

    df = load_raw_data()

    cleaned_df = clean_data(
        df,
        remove_exact_duplicates=False
    )

    summary = cleaned_df.attrs.get(
        "cleaning_summary",
        {}
    )

    print("\n========== DATA CLEANING REPORT ==========")

    print(
        "Original Shape:",
        df.shape
    )

    print(
        "Cleaned Shape:",
        cleaned_df.shape
    )

    print(
        "Missing Values:",
        summary.get("missing_values")
    )

    print(
        "Duplicates Removed:",
        summary.get("duplicates_removed")
    )

    print(
        "Rows Preserved:",
        summary.get("rows_preserved")
    )

    print("\n========== CLEANING COMPLETED ==========")
