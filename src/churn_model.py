
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# -------------------------------------------------
# DATA PREPROCESSING
# -------------------------------------------------

class DataPreprocessor:

    def __init__(self):
        self.numeric_columns = []
        self.categorical_columns = []
        self.medians = {}
        self.categories = {}
        self.means = None
        self.stds = None
        self.feature_names = []

    def fit(self, df):

        self.numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        processed = []

        for col in self.numeric_columns:

            values = pd.to_numeric(
                df[col], errors="coerce"
            )

            median = values.median()

            if pd.isna(median):
                median = 0.0

            self.medians[col] = float(median)

            processed.append(
                values.fillna(median).to_numpy(dtype=float)
            )

            self.feature_names.append(col)

        for col in self.categorical_columns:

            values = df[col].astype("object")
            mode = values.mode(dropna=True)

            fill_value = (
                str(mode.iloc[0]) if not mode.empty else "Unknown"
            )

            values = values.fillna(fill_value).astype(str)

            unique_values = sorted(values.unique().tolist())

            self.categories[col] = unique_values

            for category in unique_values:
                processed.append(
                    (values == category).to_numpy(dtype=float)
                )
                self.feature_names.append(
                    f"{col}_{category}"
                )

        matrix = (
            np.column_stack(processed)
            if processed else np.zeros((len(df), 0))
        )

        self.means = matrix.mean(axis=0)
        self.stds = matrix.std(axis=0)

        self.stds[self.stds == 0] = 1.0

        return self

    def transform(self, df):

        processed = []

        for col in self.numeric_columns:

            values = pd.to_numeric(
                df[col], errors="coerce"
            ).fillna(self.medians[col])

            processed.append(values.to_numpy(dtype=float))

        for col in self.categorical_columns:

            values = df[col].astype("object")

            mode = self.categories[col][0]
            values = values.fillna(mode).astype(str)

            for category in self.categories[col]:
                processed.append(
                    (values == category).to_numpy(dtype=float)
                )

        matrix = (
            np.column_stack(processed)
            if processed else np.zeros((len(df), 0))
        )

        return (matrix - self.means) / self.stds


# -------------------------------------------------
# LOGISTIC REGRESSION - NUMPY
# -------------------------------------------------

class NumpyLogisticRegression:

    def __init__(self, learning_rate=0.05, epochs=1500):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        positive_weight = len(y) / (2 * max(np.sum(y), 1))
        negative_weight = len(y) / (2 * max(np.sum(y == 0), 1))

        sample_weights = np.where(
            y == 1, positive_weight, negative_weight
        )

        for _ in range(self.epochs):

            probabilities = self.sigmoid(
                np.dot(X, self.weights) + self.bias
            )

            errors = (probabilities - y) * sample_weights

            dw = np.dot(X.T, errors) / n_samples
            db = np.sum(errors) / n_samples

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict_proba(self, X):

        probabilities = self.sigmoid(
            np.dot(X, self.weights) + self.bias
        )

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict(self, X):
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


# -------------------------------------------------
# DECISION TREE ENSEMBLE
# -------------------------------------------------

class DecisionStump:

    def __init__(self, max_features=20):
        self.feature = None
        self.threshold = None
        self.left_probability = 0.0
        self.right_probability = 0.0
        self.max_features = max_features

    def fit(self, X, y, rng):

        n_samples, n_features = X.shape

        if n_features == 0:
            self.left_probability = float(np.mean(y))
            self.right_probability = self.left_probability
            return self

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

            left_mean = np.mean(y[left])
            right_mean = np.mean(y[right])

            score = (
                np.sum((y[left] - left_mean) ** 2)
                + np.sum((y[right] - right_mean) ** 2)
            )

            if score < best_score:

                best_score = score
                self.feature = int(feature)
                self.threshold = threshold

                self.left_probability = float(left_mean)
                self.right_probability = float(right_mean)

        if self.feature is None:
            probability = float(np.mean(y))
            self.left_probability = probability
            self.right_probability = probability

        return self

    def predict_proba(self, X):

        if self.feature is None:
            probabilities = np.full(
                len(X), self.left_probability
            )
        else:
            probabilities = np.where(
                X[:, self.feature] <= self.threshold,
                self.left_probability,
                self.right_probability
            )

        return probabilities


class NumpyTreeEnsemble:

    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):

        rng = np.random.default_rng(self.random_state)

        self.trees = []

        for _ in range(self.n_estimators):

            indices = rng.choice(
                len(X), size=len(X), replace=True
            )

            tree = DecisionStump()
            tree.fit(X[indices], y[indices], rng)

            self.trees.append(tree)

        return self

    def predict_proba(self, X):

        probabilities = np.mean(
            [tree.predict_proba(X) for tree in self.trees],
            axis=0
        )

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict(self, X):
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)


# -------------------------------------------------
# MODEL PIPELINE
# -------------------------------------------------

class ChurnPipeline:

    def __init__(self, classifier):
        self.preprocessor = DataPreprocessor()
        self.classifier = classifier

    def fit(self, X, y):

        self.preprocessor.fit(X)
        transformed = self.preprocessor.transform(X)

        self.classifier.fit(transformed, y)

        return self

    def predict(self, X):

        transformed = self.preprocessor.transform(X)
        return self.classifier.predict(transformed)

    def predict_proba(self, X):

        transformed = self.preprocessor.transform(X)
        return self.classifier.predict_proba(transformed)


# -------------------------------------------------
# EVALUATION METRICS
# -------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities):

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    tp = np.sum((y_true == 1) & (predictions == 1))
    tn = np.sum((y_true == 0) & (predictions == 0))
    fp = np.sum((y_true == 0) & (predictions == 1))
    fn = np.sum((y_true == 1) & (predictions == 0))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    positive = probabilities[y_true == 1]
    negative = probabilities[y_true == 0]

    if len(positive) and len(negative):
        auc = (
            np.sum(positive[:, None] > negative[None, :])
            + 0.5 * np.sum(
                positive[:, None] == negative[None, :]
            )
        ) / (len(positive) * len(negative))
    else:
        auc = 0.5

    return {
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
        "ROC-AUC": round(auc * 100, 2)
    }


# -------------------------------------------------
# TRAIN AND COMPARE
# -------------------------------------------------

def train_and_compare_models(df):

    data = df.copy()

    data = data.drop(
        columns=["customerID"], errors="ignore"
    )

    if "Churn" not in data.columns:
        raise ValueError("Dataset must contain a Churn column.")

    data["Churn"] = (
        data["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    data = data.dropna(subset=["Churn"])

    X = data.drop(columns=["Churn"])
    y = data["Churn"].astype(int).to_numpy()

    rng = np.random.default_rng(42)

    indices = np.arange(len(X))
    rng.shuffle(indices)

    split_index = int(len(indices) * 0.80)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y[train_indices]
    y_test = y[test_indices]

    models = {
        "Logistic Regression": ChurnPipeline(
            NumpyLogisticRegression()
        ),
        "Decision Tree Ensemble": ChurnPipeline(
            NumpyTreeEnsemble(n_estimators=100)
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
            y_test, predictions, probabilities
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


# -------------------------------------------------
# SAVE BEST MODEL
# -------------------------------------------------

def save_best_model(training_result):

    results = training_result["results"]
    models = training_result["models"]

    best_model_name = results["F1 Score"].idxmax()
    best_model = models[best_model_name]

    project_root = Path(__file__).resolve().parent.parent

    model_folder = project_root / "models"
    model_folder.mkdir(parents=True, exist_ok=True)

    # New filename: old sklearn model remains untouched.
    model_path = model_folder / "best_churn_model_numpy.joblib"

    joblib.dump(best_model, model_path)

    return {
        "model_name": best_model_name,
        "model_path": str(model_path),
        "model": best_model
    }
