
import time
from pathlib import Path

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import create_preprocessor
from src.feature_engineering import create_features


# MLflow Tracking Setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")


def train_classification_models(df):

    # Create a copy of the original dataset
    df = df.copy()

    # Convert column names into lowercase
    df.columns = df.columns.str.lower()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Create additional features
    df = create_features(df)

    # Convert numerical addiction level into categories
    df["addiction_category"] = pd.cut(
        df["addiction_level"],
        bins=[0, 4, 7, 10.000001],
        labels=["Low", "Medium", "High"],
        right=False
    )

    # Remove rows where target category is missing
    df = df.dropna(subset=["addiction_category"])

    # Define target column
    y = df["addiction_category"]

    # Remove target and unwanted columns
    drop_columns = [
        "addiction_level",
        "addiction_category",
        "name",
        "user_id",
        "id",
        "location"
    ]

    # Create independent features
    X = df.drop(
        columns=[
            col for col in drop_columns
            if col in df.columns
        ]
    )

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Define classification models
    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ),

        "Gaussian Naive Bayes": GaussianNB()
    }

    # Create list to store model results
    results = []

    # Create dictionary to store trained models
    trained_models = {}

    # Create model storage folder
    Path("saved_models/classification").mkdir(
        parents=True,
        exist_ok=True
    )

    # Create reports folder
    Path("reports/model_comparison").mkdir(
        parents=True,
        exist_ok=True
    )

    # Loop through every classification model
    for name, model in models.items():

        # Create a separate MLflow experiment for each algorithm
        experiment_name = name.replace(" ", "_")

        mlflow.set_experiment(experiment_name)

        # Start a run inside that algorithm's experiment
        with mlflow.start_run(run_name=name):

            # Record training start time
            start_time = time.time()

            # Create pipeline
            pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("model", model)
            ])

            # Train the pipeline
            pipeline.fit(X_train, y_train)

            # Calculate training time
            fit_time = time.time() - start_time

            # Predict training data
            train_predictions = pipeline.predict(X_train)

            # Predict testing data
            test_predictions = pipeline.predict(X_test)

            # Calculate training accuracy
            train_accuracy = accuracy_score(
                y_train,
                train_predictions
            )

            # Calculate testing accuracy
            test_accuracy = accuracy_score(
                y_test,
                test_predictions
            )

            # Calculate weighted precision
            precision = precision_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            )

            # Calculate weighted recall
            recall = recall_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            )

            # Calculate weighted F1 score
            f1 = f1_score(
                y_test,
                test_predictions,
                average="weighted",
                zero_division=0
            )

            # Perform 5-fold cross validation
            # n_jobs=1 reduces memory usage on Windows
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=5,
                scoring="accuracy",
                n_jobs=1
            )

            cv_accuracy = cv_scores.mean()

            # Calculate overfit gap
            overfit_gap = train_accuracy - test_accuracy

            # MLflow: Log parameters
            model_params = {
                key: str(value)
                for key, value in model.get_params().items()
            }

            mlflow.log_params(model_params)

            mlflow.log_param("model_name", name)
            mlflow.log_param("task", "Classification")
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("cross_validation_folds", 5)

            # MLflow: Log evaluation metrics
            mlflow.log_metrics({

                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "cv_accuracy": cv_accuracy,
                "fit_time": fit_time,
                "overfit_gap": overfit_gap

            })

            # MLflow: Log trained pipeline
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

            # Store evaluation results
            results.append({

                "Model": name,
                "Train Accuracy": train_accuracy,
                "Test Accuracy": test_accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "CV Accuracy": cv_accuracy,
                "Fit Time": fit_time,
                "Overfit Gap": overfit_gap

            })

            # Generate confusion matrix
            cm = confusion_matrix(
                y_test,
                test_predictions,
                labels=["Low", "Medium", "High"]
            )

            # Convert confusion matrix into dataframe
            cm_df = pd.DataFrame(
                cm,
                index=[
                    "Actual Low",
                    "Actual Medium",
                    "Actual High"
                ],
                columns=[
                    "Predicted Low",
                    "Predicted Medium",
                    "Predicted High"
                ]
            )

            # Generate classification report
            report = classification_report(
                y_test,
                test_predictions,
                zero_division=0
            )

            # Create safe filename
            filename = name.lower().replace(" ", "_") + ".pkl"

            # Save trained pipeline using joblib
            joblib.dump(
                pipeline,
                f"saved_models/classification/{filename}"
            )

            # Store trained model
            trained_models[name] = pipeline

            # Save confusion matrix
            cm_path = (
                f"reports/model_comparison/"
                f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
            )

            cm_df.to_csv(cm_path)

            # Save classification report
            report_path = (
                f"reports/model_comparison/"
                f"{name.lower().replace(' ', '_')}_report.txt"
            )

            with open(report_path, "w") as file:
                file.write(report)

            # Log reports as MLflow artifacts
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(report_path)

            # Display completion message
            print(
                f"{name} completed and logged in MLflow!"
            )

    # Convert results list into dataframe
    results_df = pd.DataFrame(results)

    # Save model comparison results
    results_path = (
        "reports/model_comparison/classification_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # Return results and trained models
    return (
        results_df,
        trained_models,
        X_train,
        X_test,
        y_train,
        y_test
    )


if __name__ == "__main__":

    # Load dataset
    df = pd.read_csv(
        "data/phone_addiction_dataset.csv"
    )

    # Train all classification models
    results, models, X_train, X_test, y_train, y_test = (
        train_classification_models(df)
    )

    # Display model comparison
    print("\nCLASSIFICATION MODEL COMPARISON")

    print(results.to_string(index=False))
