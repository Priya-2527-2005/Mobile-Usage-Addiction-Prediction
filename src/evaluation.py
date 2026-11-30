
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.feature_engineering import create_features
from src.preprocessing import create_preprocessor

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


# Create evaluation folder
Path("reports/evaluation").mkdir(
    parents=True,
    exist_ok=True
)


# ----------------------------------
# REGRESSION EVALUATION
# ----------------------------------

def evaluate_regression(df):

    df = df.copy()
    df.columns = df.columns.str.lower()
    df = df.drop_duplicates()

    df = create_features(df)

    y = df["addiction_level"]

    X = df.drop(
        columns=[
            "addiction_level",
            "name",
            "user_id",
            "id",
            "location"
        ],
        errors="ignore"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": mean_squared_error(
                y_test, predictions
            ) ** 0.5,
            "R2 Score": r2_score(y_test, predictions)
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="R2 Score",
        ascending=False
    )

    results_df.to_csv(
        "reports/evaluation/regression_evaluation.csv",
        index=False
    )

    print("\nREGRESSION EVALUATION")
    print(results_df.to_string(index=False))

    return results_df


# ----------------------------------
# CLASSIFICATION EVALUATION
# ----------------------------------

def evaluate_classification(df):

    df = df.copy()
    df.columns = df.columns.str.lower()
    df = df.drop_duplicates()

    df = create_features(df)

    df["addiction_category"] = pd.cut(
        df["addiction_level"],
        bins=[0, 4, 7, 10.000001],
        labels=["Low", "Medium", "High"],
        right=False
    )

    df = df.dropna(subset=["addiction_category"])

    y = df["addiction_category"]

    X = df.drop(
        columns=[
            "addiction_level",
            "addiction_category",
            "name",
            "user_id",
            "id",
            "location"
        ],
        errors="ignore"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": SVC(),
        "Gaussian Naive Bayes": GaussianNB()
    }

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    results_df.to_csv(
        "reports/evaluation/classification_evaluation.csv",
        index=False
    )

    print("\nCLASSIFICATION EVALUATION")
    print(results_df.to_string(index=False))

    return results_df


# ----------------------------------
# MAIN EXECUTION
# ----------------------------------

if __name__ == "__main__":

    # Load dataset
    df = pd.read_csv(
        "data/phone_addiction_dataset.csv"
    )

    # Evaluate regression models
    regression_results = evaluate_regression(df)

    # Evaluate classification models
    classification_results = evaluate_classification(df)

    print("\nModel evaluation completed!")
