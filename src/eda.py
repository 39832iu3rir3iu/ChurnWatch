
from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_DIR = (
    BASE_DIR / "reports" / "figures"
)

sns.set_theme(style="whitegrid")


# =====================================
# COMMON HELPERS
# =====================================

def safe_filename(value):
    """Convert column names into safe filenames."""

    value = str(value).strip().lower()

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    return value.strip("_") or "column"


def normalize_label(value):
    """Normalize target labels."""

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


def save_figure(fig, output_dir, filename):
    """Save a chart and close its figure."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = output_dir / filename

    fig.savefig(
        file_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return file_path


# =====================================
# DATASET OVERVIEW
# =====================================

def generate_dataset_overview(df):
    """Generate general dataset statistics."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    return {
        "shape": df.shape,
        "records": len(df),
        "columns": len(df.columns),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "duplicate_records": int(
            df.duplicated().sum()
        ),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "data_types": df.dtypes.astype(str).to_dict(),
        "numeric_summary": (
            df[numeric_columns].describe()
            if numeric_columns
            else pd.DataFrame()
        )
    }


# =====================================
# TARGET VALIDATION
# =====================================

def validate_target(
    df,
    target_column=None,
    positive_label=None
):
    """
    Validate a confirmed binary target.

    Churn-specific analysis is not assumed.
    """

    if (
        not target_column
        or target_column not in df.columns
    ):
        return None

    normalized = df[target_column].map(
        normalize_label
    )

    classes = normalized.dropna().unique()

    if len(classes) != 2:
        return None

    if positive_label is not None:

        positive_value = normalize_label(
            positive_label
        )

        if positive_value not in classes:
            return None

    return {
        "column": target_column,
        "classes": list(classes),
        "positive_label": positive_label
    }


# =====================================
# 1. TARGET DISTRIBUTION
# =====================================

def plot_target_distribution(
    df,
    target_column,
    output_dir
):
    """Plot distribution of a confirmed target."""

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.countplot(
        data=df,
        x=target_column,
        hue=target_column,
        legend=False,
        ax=ax
    )

    ax.set_title(
        f"{target_column} Distribution"
    )

    ax.set_xlabel(target_column)

    ax.set_ylabel("Number of Records")

    ax.tick_params(
        axis="x",
        rotation=20
    )

    return save_figure(
        fig,
        output_dir,
        f"{safe_filename(target_column)}_distribution.png"
    )


# =====================================
# 2. CATEGORICAL DISTRIBUTION
# =====================================

def plot_categorical_distribution(
    df,
    column,
    output_dir,
    top_n=15
):
    """Plot the most frequent categories."""

    counts = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(top_n)
        .sort_values(ascending=True)
    )

    if counts.empty:
        return None

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    counts.plot(
        kind="barh",
        ax=ax
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel("Number of Records")

    ax.set_ylabel(column)

    return save_figure(
        fig,
        output_dir,
        f"{safe_filename(column)}_distribution.png"
    )


# =====================================
# 3. NUMERIC DISTRIBUTION
# =====================================

def plot_numeric_distribution(
    df,
    column,
    output_dir
):
    """Plot histogram for a numeric column."""

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if values.empty:
        return None

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.histplot(
        values,
        kde=len(values) > 1,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel(column)

    ax.set_ylabel("Frequency")

    return save_figure(
        fig,
        output_dir,
        f"{safe_filename(column)}_histogram.png"
    )


# =====================================
# 4. NUMERIC VS TARGET
# =====================================

def plot_numeric_vs_target(
    df,
    numeric_column,
    target_column,
    output_dir
):
    """Compare numeric values across target classes."""

    plot_df = df[
        [numeric_column, target_column]
    ].copy()

    plot_df[numeric_column] = pd.to_numeric(
        plot_df[numeric_column],
        errors="coerce"
    )

    plot_df = plot_df.dropna()

    if plot_df.empty:
        return None

    if plot_df[target_column].nunique() != 2:
        return None

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    sns.boxplot(
        data=plot_df,
        x=target_column,
        y=numeric_column,
        hue=target_column,
        legend=False,
        ax=ax
    )

    ax.set_title(
        f"{numeric_column} vs {target_column}"
    )

    ax.set_xlabel(target_column)

    ax.set_ylabel(numeric_column)

    ax.tick_params(
        axis="x",
        rotation=15
    )

    return save_figure(
        fig,
        output_dir,
        (
            f"{safe_filename(numeric_column)}"
            f"_vs_{safe_filename(target_column)}.png"
        )
    )


# =====================================
# 5. CATEGORICAL VS TARGET
# =====================================

def plot_categorical_vs_target(
    df,
    categorical_column,
    target_column,
    output_dir,
    top_n=12
):
    """Compare categorical groups across target classes."""

    plot_df = df[
        [categorical_column, target_column]
    ].copy()

    plot_df[categorical_column] = (
        plot_df[categorical_column]
        .fillna("Missing")
        .astype(str)
    )

    plot_df[target_column] = (
        plot_df[target_column]
        .astype(str)
    )

    top_categories = (
        plot_df[categorical_column]
        .value_counts()
        .head(top_n)
        .index
    )

    plot_df = plot_df[
        plot_df[categorical_column].isin(
            top_categories
        )
    ]

    if plot_df.empty:
        return None

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    sns.countplot(
        data=plot_df,
        x=categorical_column,
        hue=target_column,
        ax=ax
    )

    ax.set_title(
        f"{categorical_column} vs {target_column}"
    )

    ax.set_xlabel(categorical_column)

    ax.set_ylabel("Number of Records")

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.legend(
        title=target_column
    )

    return save_figure(
        fig,
        output_dir,
        (
            f"{safe_filename(categorical_column)}"
            f"_vs_{safe_filename(target_column)}.png"
        )
    )


# =====================================
# 6. GROUP ANALYSIS
# =====================================

def generate_group_analysis(
    df,
    target_column,
    positive_label
):
    """
    Generate positive-target percentages by category.

    Only works with a confirmed binary target.
    """

    if (
        not target_column
        or target_column not in df.columns
        or positive_label is None
    ):
        return {}

    normalized_target = df[
        target_column
    ].map(normalize_label)

    classes = normalized_target.dropna().unique()

    positive_value = normalize_label(
        positive_label
    )

    if (
        len(classes) != 2
        or positive_value not in classes
    ):
        return {}

    valid_mask = normalized_target.notna()

    analysis_df = df.loc[
        valid_mask
    ].copy()

    analysis_df["_positive_target"] = (
        normalized_target.loc[valid_mask]
        == positive_value
    ).astype(int)

    categorical_columns = analysis_df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    excluded = {
        target_column,
        "_positive_target"
    }

    categorical_columns = [
        column
        for column in categorical_columns
        if column not in excluded
        and analysis_df[column].nunique(dropna=True) <= 30
    ]

    group_results = {}

    for column in categorical_columns:

        grouped = (
            analysis_df
            .groupby(
                column,
                dropna=False,
                observed=False
            )
            .agg(
                Records=("_positive_target", "size"),
                Positive_Records=("_positive_target", "sum"),
                Positive_Rate=("_positive_target", "mean")
            )
            .reset_index()
        )

        grouped["Positive_Rate"] = (
            grouped["Positive_Rate"] * 100
        ).round(2)

        group_results[column] = grouped

    return group_results


# =====================================
# MAIN EDA FUNCTION
# =====================================

def run_eda(
    df,
    target_column=None,
    positive_label=None,
    output_dir=None,
    max_numeric_columns=12,
    max_categorical_columns=12
):
    """
    Run generic exploratory data analysis.

    Works with any tabular dataset.
    Target-specific analysis is optional.

    Returns:
        Dictionary containing dataset overview,
        generated chart paths and group analysis.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    df = df.copy()

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_OUTPUT_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    overview = generate_dataset_overview(
        df
    )

    numeric_columns = overview[
        "numeric_columns"
    ][:max_numeric_columns]

    categorical_columns = overview[
        "categorical_columns"
    ][:max_categorical_columns]

    target_info = validate_target(
        df,
        target_column,
        positive_label
    )

    chart_paths = []

    # ---------------------------------
    # Target distribution
    # ---------------------------------

    if target_info is not None:

        path = plot_target_distribution(
            df,
            target_column,
            output_dir
        )

        if path:
            chart_paths.append(path)

    # ---------------------------------
    # Numeric distributions
    # ---------------------------------

    for column in numeric_columns:

        path = plot_numeric_distribution(
            df,
            column,
            output_dir
        )

        if path:
            chart_paths.append(path)

    # ---------------------------------
    # Categorical distributions
    # ---------------------------------

    for column in categorical_columns:

        if column == target_column:
            continue

        path = plot_categorical_distribution(
            df,
            column,
            output_dir
        )

        if path:
            chart_paths.append(path)

    # ---------------------------------
    # Target comparisons
    # ---------------------------------

    if target_info is not None:

        for column in numeric_columns:

            if column == target_column:
                continue

            path = plot_numeric_vs_target(
                df,
                column,
                target_column,
                output_dir
            )

            if path:
                chart_paths.append(path)

        for column in categorical_columns:

            if column == target_column:
                continue

            path = plot_categorical_vs_target(
                df,
                column,
                target_column,
                output_dir
            )

            if path:
                chart_paths.append(path)

    # ---------------------------------
    # Group analysis
    # ---------------------------------

    group_analysis = {}

    if target_info is not None:

        group_analysis = generate_group_analysis(
            df,
            target_column,
            positive_label
        )

    return {
        "overview": overview,
        "target_info": target_info,
        "chart_paths": chart_paths,
        "group_analysis": group_analysis,
        "output_directory": str(output_dir),
        "charts_generated": len(chart_paths)
    }


# =====================================
# STANDALONE EXECUTION
# =====================================

if __name__ == "__main__":

    from src.data_loader import load_data

    print(
        "\n========== EXPLORATORY DATA ANALYSIS =========="
    )

    try:

        # Default standalone execution uses the demo dataset.
        df = load_data(
            source="csv"
        )

        # Use the demo target only when it exists.
        target_column = (
            "Churn"
            if "Churn" in df.columns
            else None
        )

        positive_label = None

        if target_column:

            labels = (
                df[target_column]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
            )

            known_positive_labels = [
                "Yes",
                "yes",
                "Churned",
                "churned",
                "True",
                "true",
                "1"
            ]

            for label in known_positive_labels:

                if any(
                    normalize_label(value)
                    == normalize_label(label)
                    for value in labels
                ):
                    positive_label = label
                    break

        result = run_eda(
            df=df,
            target_column=target_column,
            positive_label=positive_label
        )

        overview = result["overview"]

        print(
            "\nDataset Shape:",
            overview["shape"]
        )

        print(
            "\nMissing Values:",
            overview["missing_values"]
        )

        print(
            "\nDuplicate Records:",
            overview["duplicate_records"]
        )

        print(
            "\nNumeric Columns:",
            overview["numeric_columns"]
        )

        print(
            "\nCategorical Columns:",
            overview["categorical_columns"]
        )

        if result["target_info"]:

            print(
                "\nTarget Distribution:"
            )

            print(
                df[target_column].value_counts(
                    dropna=False
                )
            )

        else:

            print(
                "\nTarget-specific analysis unavailable."
            )

        print(
            "\nCharts Generated:",
            result["charts_generated"]
        )

        print(
            "\nCharts saved in:",
            result["output_directory"]
        )

        print(
            "\n========== EDA COMPLETED =========="
        )

    except Exception as error:

        print(
            f"\nEDA failed: {error}"
        )
