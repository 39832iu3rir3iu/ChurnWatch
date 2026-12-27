
"""
ChurnWatch - Universal Churn Prediction Model

Supports binary classification datasets from different industries.

Models:
1. Logistic Regression (NumPy)
2. Decision Stump Ensemble (NumPy)

No scikit-learn dependency in the main model pipeline.
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# =================================================
# PROJECT CONFIGURATION
# =================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FOLDER = PROJECT_ROOT / "models"


# =================================================
# LABEL NORMALIZATION
# =================================================

def normalize_label(value):
    """Normalize target labels for consistent comparison."""

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


# =================================================
# DATASET IDENTITY
# =================================================

def generate_dataset_key(
    df,
    target_column,
    positive_label,
    id_column=None
):
    """
    Generate a dataset fingerprint.

    Row order does not affect the fingerprint.
    Duplicate rows are retained in the fingerprint.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    metadata = {
        "target": str(target_column),
        "positive_label": normalize_label(positive_label),
        "id_column": str(id_column),
        "columns": [str(col) for col in df.columns],
        "dtypes": [str(dtype) for dtype in df.dtypes]
    }

    metadata_string = repr(metadata)

    try:
        row_hashes = pd.util.hash_pandas_object(
            df,
            index=False
        )

    except (TypeError, ValueError):
        row_hashes = pd.util.hash_pandas_object(
            df.astype("string").fillna("<MISSING>"),
            index=False
        )

    # Sorting makes the fingerprint independent of row order.
    sorted_hashes = np.sort(row_hashes.to_numpy(dtype=np.uint64))

    digest = hashlib.sha256()

    digest.update(metadata_string.encode("utf-8"))
    digest.update(sorted_hashes.tobytes())

    return digest.hexdigest()[:20]


# =================================================
# TARGET CONVERSION
# =================================================

def convert_target_labels(
    df,
    target_column,
    positive_label
):
    """Convert a confirmed binary target into 0 and 1."""

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    positive_value = normalize_label(positive_label)

    if positive_value is None:
        raise ValueError("Positive label cannot be empty.")

    labels = df[target_column].map(normalize_label)

    valid_labels = labels.dropna().unique().tolist()

    if len(valid_labels) != 2:
        raise ValueError(
            "Binary classification requires exactly two target classes. "
            f"Found: {valid_labels}"
        )

    if positive_value not in valid_labels:
        raise ValueError(
            f"Positive label '{positive_label}' was not found. "
            f"Available values: {valid_labels}"
        )

    negative_value = next(
        value for value in valid_labels
        if value != positive_value
    )

    converted = labels.map({
        positive_value: 1,
        negative_value: 0
    })

    return converted, positive_value, negative_value


# =================================================
# DATA PREPROCESSING
# =================================================

class DataPreprocessor:
    """NumPy-based numeric and categorical preprocessing."""

    def __init__(self):

        self.numeric_columns = []
        self.categorical_columns = []

        self.medians = {}
        self.categories = {}
        self.category_fill_values = {}

        self.means = None
        self.stds = None

        self.feature_names = []
        self.input_columns = []

    def fit(self, df):

        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("Training features are empty.")

        self.input_columns = df.columns.tolist()

        self.numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.categorical_columns = [
            col for col in df.columns
            if col not in self.numeric_columns
        ]

        self.medians = {}
        self.categories = {}
        self.category_fill_values = {}
        self.feature_names = []

        processed = []

        # -----------------------------------------
        # NUMERIC FEATURES
        # -----------------------------------------

        for col in self.numeric_columns:

            values = pd.to_numeric(
                df[col],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            median = values.median()

            if pd.isna(median):
                median = 0.0

            self.medians[col] = float(median)

            processed.append(
                values.fillna(median).to_numpy(dtype=float)
            )

            self.feature_names.append(str(col))

        # -----------------------------------------
        # CATEGORICAL FEATURES
        # -----------------------------------------

        for col in self.categorical_columns:

            values = df[col].astype("string")

            values = values.str.strip()
            values = values.replace("", pd.NA)

            mode = values.mode(dropna=True)

            fill_value = (
                str(mode.iloc[0])
                if not mode.empty
                else "Unknown"
            )

            self.category_fill_values[col] = fill_value

            values = values.fillna(fill_value).astype(str)

            unique_values = sorted(
                values.unique().tolist()
            )

            self.categories[col] = unique_values

            for category in unique_values:

                processed.append(
                    (values == category).to_numpy(dtype=float)
                )

                self.feature_names.append(
                    f"{col}_{category}"
                )

        if not processed:
            raise ValueError("No usable features found.")

        matrix = np.column_stack(processed)

        self.means = matrix.mean(axis=0)
        self.stds = matrix.std(axis=0)

        self.stds[self.stds == 0] = 1.0

        return self

    def transform(self, df):

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        df = df.copy()

        missing_columns = [
            col for col in self.input_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required feature columns: {missing_columns}"
            )

        df = df[self.input_columns]

        processed = []

        # -----------------------------------------
        # NUMERIC TRANSFORMATION
        # -----------------------------------------

        for col in self.numeric_columns:

            values = pd.to_numeric(
                df[col],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            values = values.fillna(self.medians[col])

            processed.append(
                values.to_numpy(dtype=float)
            )

        # -----------------------------------------
        # CATEGORICAL TRANSFORMATION
        # -----------------------------------------

        for col in self.categorical_columns:

            values = df[col].astype("string")

            values = values.str.strip()
            values = values.replace("", pd.NA)

            values = values.fillna(
                self.category_fill_values[col]
            ).astype(str)

            for category in self.categories[col]:

                processed.append(
                    (values == category).to_numpy(dtype=float)
                )

            # Unknown categories automatically become all-zero
            # for this column's one-hot encoded features.

        if not processed:
            raise ValueError("No usable features found.")

        matrix = np.column_stack(processed)

        return (
            matrix - self.means
        ) / self.stds


# =================================================
# LOGISTIC REGRESSION - NUMPY
# =================================================

class NumpyLogisticRegression:

    def __init__(
        self,
        learning_rate=0.05,
        epochs=1500
    ):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):

        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        n_samples, n_features = X.shape

        if n_samples == 0 or n_features == 0:
            raise ValueError("Invalid training matrix.")

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        positive_count = max(np.sum(y == 1), 1)
        negative_count = max(np.sum(y == 0), 1)

        positive_weight = n_samples / (2 * positive_count)
        negative_weight = n_samples / (2 * negative_count)

        sample_weights = np.where(
            y == 1,
            positive_weight,
            negative_weight
        )

        for _ in range(self.epochs):

            probabilities = self.sigmoid(
                np.dot(X, self.weights) + self.bias
            )

            errors = (
                probabilities - y
            ) * sample_weights

            dw = np.dot(X.T, errors) / n_samples
            db = np.sum(errors) / n_samples

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict_proba(self, X):

        probabilities = self.sigmoid(
            np.dot(X, self.weights) + self.bias
        )

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


# =================================================
# DECISION STUMP
# =================================================

class DecisionStump:

    def __init__(self, max_features=20):

        self.feature = None
        self.threshold = None

        self.left_probability = 0.0
        self.right_probability = 0.0

        self.max_features = max_features

    def fit(self, X, y, rng):

        n_samples, n_features = X.shape

        if n_features == 0 or n_samples == 0:
            raise ValueError("Invalid data for decision stump.")

        selected = rng.choice(
            n_features,
            size=min(n_features, self.max_features),
            replace=False
        )

        best_score = float("inf")

        for feature in selected:

            values = X[:, feature]

            if np.min(values) == np.max(values):
                continue

            threshold = float(np.median(values))

            left = values <= threshold
            right = ~left

            if not left.any() or not right.any():
                continue

            left_mean = float(np.mean(y[left]))
            right_mean = float(np.mean(y[right]))

            score = (
                np.sum((y[left] - left_mean) ** 2)
                + np.sum((y[right] - right_mean) ** 2)
            )

            if score < best_score:

                best_score = score

                self.feature = int(feature)
                self.threshold = threshold

                self.left_probability = left_mean
                self.right_probability = right_mean

        if self.feature is None:

            probability = float(np.mean(y))

            self.left_probability = probability
            self.right_probability = probability

        return self

    def predict_proba(self, X):

        if self.feature is None:

            probabilities = np.full(
                len(X),
                self.left_probability
            )

        else:

            probabilities = np.where(
                X[:, self.feature] <= self.threshold,
                self.left_probability,
                self.right_probability
            )

        return probabilities


# =================================================
# DECISION STUMP ENSEMBLE
# =================================================

class NumpyTreeEnsemble:

    def __init__(
        self,
        n_estimators=100,
        random_state=42
    ):

        self.n_estimators = n_estimators
        self.random_state = random_state

        self.trees = []

    def fit(self, X, y):

        rng = np.random.default_rng(self.random_state)

        self.trees = []

        for _ in range(self.n_estimators):

            indices = rng.choice(
                len(X),
                size=len(X),
                replace=True
            )

            tree = DecisionStump()

            tree.fit(
                X[indices],
                y[indices],
                rng
            )

            self.trees.append(tree)

        return self

    def predict_proba(self, X):

        if not self.trees:
            raise ValueError("Model has not been trained.")

        probabilities = np.mean(
            [
                tree.predict_proba(X)
                for tree in self.trees
            ],
            axis=0
        )

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


# =================================================
# MODEL PIPELINE
# =================================================

class ChurnPipeline:

    def __init__(self, classifier):

        self.preprocessor = DataPreprocessor()
        self.classifier = classifier

    def fit(self, X, y):

        self.preprocessor.fit(X)

        transformed = self.preprocessor.transform(X)

        self.classifier.fit(
            transformed,
            y
        )

        return self

    def predict(self, X):

        transformed = self.preprocessor.transform(X)

        return self.classifier.predict(transformed)

    def predict_proba(self, X):

        transformed = self.preprocessor.transform(X)

        return self.classifier.predict_proba(transformed)


# =================================================
# EVALUATION METRICS
# =================================================

def calculate_metrics(
    y_true,
    predictions,
    probabilities
):

    y_true = np.asarray(y_true, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    tp = np.sum((y_true == 1) & (predictions == 1))
    tn = np.sum((y_true == 0) & (predictions == 0))
    fp = np.sum((y_true == 0) & (predictions == 1))
    fn = np.sum((y_true == 1) & (predictions == 0))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    # Rank-based ROC-AUC avoids a large pairwise matrix.

    positive_mask = y_true == 1
    negative_mask = y_true == 0

    positive_count = int(np.sum(positive_mask))
    negative_count = int(np.sum(negative_mask))

    if positive_count and negative_count:

        ranks = pd.Series(probabilities).rank(
            method="average"
        ).to_numpy()

        rank_sum = np.sum(ranks[positive_mask])

        auc = (
            rank_sum
            - positive_count * (positive_count + 1) / 2
        ) / (positive_count * negative_count)

    else:
        auc = np.nan

    return {
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
        "ROC-AUC": (
            round(auc * 100, 2)
            if not np.isnan(auc)
            else None
        )
    }


# =================================================
# STRATIFIED TRAIN TEST SPLIT
# =================================================

def stratified_split(
    y,
    test_size=0.20,
    random_state=42
):

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    rng = np.random.default_rng(random_state)

    train_indices = []
    test_indices = []

    for class_value in [0, 1]:

        class_indices = np.where(y == class_value)[0]

        if len(class_indices) < 2:
            raise ValueError(
                "Each target class must contain at least "
                "2 records for evaluation."
            )

        class_indices = class_indices.copy()
        rng.shuffle(class_indices)

        test_count = max(
            1,
            int(round(len(class_indices) * test_size))
        )

        test_count = min(
            test_count,
            len(class_indices) - 1
        )

        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (
        np.asarray(train_indices, dtype=int),
        np.asarray(test_indices, dtype=int)
    )


# =================================================
# CORE MODEL TRAINING
# =================================================

def _train_models(
    X,
    y,
    test_size=0.20,
    random_state=42
):

    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("No usable feature columns found.")

    y = np.asarray(y, dtype=int)

    if len(X) != len(y):
        raise ValueError("Feature and target row counts do not match.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary target classes are required.")

    # Remove columns containing no usable values.

    X = X.dropna(axis=1, how="all").copy()

    if X.empty:
        raise ValueError("All feature columns are empty.")

    train_indices, test_indices = stratified_split(
        y,
        test_size=test_size,
        random_state=random_state
    )

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y[train_indices]
    y_test = y[test_indices]

    models = {
        "Logistic Regression": ChurnPipeline(
            NumpyLogisticRegression()
        ),

        "Decision Tree Ensemble": ChurnPipeline(
            NumpyTreeEnsemble(
                n_estimators=100,
                random_state=random_state
            )
        )
    }

    results = {}
    trained_models = {}
    confusion_matrices = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        results[name] = calculate_metrics(
            y_test,
            predictions,
            probabilities
        )

        confusion_matrices[name] = np.array([
            [
                np.sum((y_test == 0) & (predictions == 0)),
                np.sum((y_test == 0) & (predictions == 1))
            ],
            [
                np.sum((y_test == 1) & (predictions == 0)),
                np.sum((y_test == 1) & (predictions == 1))
            ]
        ])

        trained_models[name] = model

    return {
        "results": pd.DataFrame(results).T,
        "models": trained_models,
        "confusion_matrices": confusion_matrices,
        "X_test": X_test,
        "y_test": y_test
    }


# =================================================
# IBM DEMO TRAINING - BACKWARD COMPATIBILITY
# =================================================

def train_and_compare_models(df):

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Please provide a valid dataset.")

    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a Churn column.")

    converted, _, _ = convert_target_labels(
        df,
        target_column="Churn",
        positive_label="Yes"
    )

    data = df.copy()

    data["Churn"] = converted

    data = data.dropna(subset=["Churn"]).copy()

    X = data.drop(
        columns=["Churn", "customerID", "_churn_flag", "_churn_status"],
        errors="ignore"
    )

    y = data["Churn"].astype(int).to_numpy()

    return _train_models(X, y)


# =================================================
# UNIVERSAL CUSTOM DATASET TRAINING
# =================================================

def train_custom_churn_model(
    df,
    target_column,
    positive_label,
    id_column=None
):

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Please provide a valid, non-empty dataset.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if id_column and id_column not in df.columns:
        raise ValueError(
            f"ID column '{id_column}' not found."
        )

    if id_column == target_column:
        raise ValueError(
            "Target column and ID column cannot be the same."
        )

    dataset_key = generate_dataset_key(
        df,
        target_column,
        positive_label,
        id_column
    )

    converted, positive_value, negative_value = (
        convert_target_labels(
            df,
            target_column,
            positive_label
        )
    )

    data = df.copy()

    data["_model_target"] = converted

    data = data.dropna(
        subset=["_model_target"]
    ).copy()

    excluded_columns = [
        target_column,
        "_model_target",
        "_churn_flag",
        "_churn_status"
    ]

    if id_column:
        excluded_columns.append(id_column)

    X = data.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    y = data["_model_target"].astype(int).to_numpy()

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns available after excluding "
            "the target, ID and internal columns."
        )

    if len(X) < 4:
        raise ValueError(
            "Not enough labelled records for model training."
        )

    if min(np.sum(y == 0), np.sum(y == 1)) < 2:
        raise ValueError(
            "Each target class must contain at least "
            "2 labelled records."
        )

    result = _train_models(X, y)

    result.update({
        "target_column": target_column,
        "id_column": id_column,
        "positive_label": positive_value,
        "negative_label": negative_value,
        "total_records": len(data),
        "feature_columns": result["X_test"].columns.tolist(),
        "dataset_key": dataset_key
    })

    return result


# =================================================
# SAVE BEST IBM DEMO MODEL
# =================================================

def save_best_model(training_result):

    if not training_result:
        raise ValueError("Training result is empty.")

    results = training_result["results"]
    models = training_result["models"]

    if results.empty or not models:
        raise ValueError("No trained models available.")

    best_model_name = results["F1 Score"].idxmax()
    best_model = models[best_model_name]

    MODEL_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODEL_FOLDER / "best_churn_model_numpy.joblib"

    joblib.dump(best_model, model_path)

    return {
        "model_name": best_model_name,
        "model_path": str(model_path),
        "model": best_model
    }


# =================================================
# SAVE BEST CUSTOM MODEL
# =================================================

def save_custom_best_model(training_result):

    if not training_result:
        raise ValueError("Training result is empty.")

    results = training_result["results"]
    models = training_result["models"]

    if results.empty or not models:
        raise ValueError("No trained models available.")

    dataset_key = training_result.get("dataset_key")

    if not dataset_key:
        raise ValueError(
            "Dataset identity is missing. "
            "Cannot save a dataset-specific model."
        )

    best_model_name = results["F1 Score"].idxmax()
    best_model = models[best_model_name]

    MODEL_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_FOLDER
        / f"custom_churn_model_{dataset_key}.joblib"
    )

    model_package = {
        "model": best_model,
        "model_name": best_model_name,
        "dataset_key": dataset_key,
        "target_column": training_result["target_column"],
        "id_column": training_result["id_column"],
        "positive_label": training_result["positive_label"],
        "negative_label": training_result["negative_label"],
        "feature_columns": training_result["feature_columns"],
        "total_records": training_result["total_records"],
        "metrics": results.loc[best_model_name].to_dict(),
        "artifact_version": 3
    }

    joblib.dump(model_package, model_path)

    return {
        "model_name": best_model_name,
        "model_path": str(model_path),
        "model": best_model,
        "package": model_package,
        "dataset_key": dataset_key
    }


# =================================================
# LOAD CUSTOM MODEL
# =================================================

def load_custom_model(dataset_key):

    if not dataset_key:
        return None

    model_path = (
        MODEL_FOLDER
        / f"custom_churn_model_{dataset_key}.joblib"
    )

    if not model_path.exists():
        return None

    package = joblib.load(model_path)

    if not isinstance(package, dict):
        return None

    if package.get("dataset_key") != dataset_key:
        return None

    return package
