
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def train_and_compare_models(df):

    data = df.copy()

    data = data.drop(
        columns=["customerID"],
        errors="ignore"
    )

    data["Churn"] = (
        data["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    data = data.dropna(subset=["Churn"])

    X = data.drop(columns=["Churn"])
    y = data["Churn"].astype(int)

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}
    trained_models = {}

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": round(
                accuracy_score(y_test, predictions) * 100, 2
            ),
            "Precision": round(
                precision_score(
                    y_test, predictions, zero_division=0
                ) * 100, 2
            ),
            "Recall": round(
                recall_score(
                    y_test, predictions, zero_division=0
                ) * 100, 2
            ),
            "F1 Score": round(
                f1_score(
                    y_test, predictions, zero_division=0
                ) * 100, 2
            ),
            "ROC-AUC": round(
                roc_auc_score(y_test, probabilities) * 100, 2
            )
        }

        trained_models[name] = pipeline

    return {
        "results": pd.DataFrame(results).T,
        "models": trained_models,
        "X_test": X_test,
        "y_test": y_test
    }

import joblib
from pathlib import Path


def save_best_model(training_result):
    """
    Select the model with the highest F1 score
    and save it for future predictions.
    """

    results = training_result["results"]
    models = training_result["models"]

    best_model_name = results["F1 Score"].idxmax()
    best_model = models[best_model_name]

    project_root = Path(__file__).resolve().parent.parent
    model_folder = project_root / "models"
    model_folder.mkdir(parents=True, exist_ok=True)

    model_path = model_folder / "best_churn_model.joblib"

    joblib.dump(best_model, model_path)

    return {
        "model_name": best_model_name,
        "model_path": str(model_path),
        "model": best_model
    }
