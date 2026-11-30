
import time
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import create_preprocessor
from src.feature_engineering import create_features


# MLflow Tracking Setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")


def train_regression_models(df):

    target = "addiction_level"

    # Copy dataset
    df = df.copy()
    df.columns = df.columns.str.lower()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Feature Engineering
    df = create_features(df)

    # Remove unwanted columns
    drop_columns = [
        target, "name", "user_id", "id", "location"
    ]

    X = df.drop(
        columns=[col for col in drop_columns if col in df.columns]
    )

    y = df[target]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Regression Models
    models = {

        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    results = []
    trained_models = {}

    # Create folders
    Path("saved_models/regression").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("reports/model_comparison").mkdir(
        parents=True,
        exist_ok=True
    )

    # Train every regression model
    for name, model in models.items():

        # Separate MLflow experiment for every algorithm
        experiment_name = f"Regression_{name.replace(' ', '_')}"

        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=name):

            start_time = time.time()

            # Create Pipeline
            pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("model", model)
            ])

            # Train Model
            pipeline.fit(X_train, y_train)

            fit_time = time.time() - start_time

            # Predictions
            train_predictions = pipeline.predict(X_train)
            test_predictions = pipeline.predict(X_test)

            # MAE
            train_mae = mean_absolute_error(
                y_train,
                train_predictions
            )

            test_mae = mean_absolute_error(
                y_test,
                test_predictions
            )

            # RMSE
            train_rmse = mean_squared_error(
                y_train,
                train_predictions
            ) ** 0.5

            test_rmse = mean_squared_error(
                y_test,
                test_predictions
            ) ** 0.5

            # R2 Score
            train_r2 = r2_score(
                y_train,
                train_predictions
            )

            test_r2 = r2_score(
                y_test,
                test_predictions
            )

            # 5-Fold Cross Validation
            # n_jobs=1 prevents excessive memory usage
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=5,
                scoring="r2",
                n_jobs=1
            )

            cv_r2 = cv_scores.mean()

            # Overfitting Gap
            overfit_gap = train_r2 - test_r2

            # Store Results
            results.append({

                "Model": name,
                "Train MAE": train_mae,
                "Test MAE": test_mae,
                "Train RMSE": train_rmse,
                "Test RMSE": test_rmse,
                "Train R2": train_r2,
                "Test R2": test_r2,
                "CV R2": cv_r2,
                "Fit Time": fit_time,
                "Overfit Gap": overfit_gap

            })

            # MLflow: Log Parameters
            mlflow.log_params({
                key: str(value)
                for key, value in model.get_params().items()
            })

            mlflow.log_param("model_name", name)
            mlflow.log_param("task", "Regression")
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("cross_validation_folds", 5)

            # MLflow: Log Metrics
            mlflow.log_metrics({

                "train_mae": train_mae,
                "test_mae": test_mae,
                "train_rmse": train_rmse,
                "test_rmse": test_rmse,
                "train_r2": train_r2,
                "test_r2": test_r2,
                "cv_r2": cv_r2,
                "fit_time": fit_time,
                "overfit_gap": overfit_gap

            })

            # MLflow: Log Model
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

            # Save Local Model
            filename = name.lower().replace(" ", "_") + ".pkl"

            joblib.dump(
                pipeline,
                f"saved_models/regression/{filename}"
            )

            trained_models[name] = pipeline

            print(
                f"{name} completed and logged in MLflow!"
            )

    # Results DataFrame
    results_df = pd.DataFrame(results)

    # Save Comparison Results
    results_df.to_csv(
        "reports/model_comparison/regression_results.csv",
        index=False
    )

    return (
        results_df,
        trained_models,
        X_train,
        X_test,
        y_train,
        y_test
    )


if __name__ == "__main__":

    # Load Dataset
    df = pd.read_csv(
        "data/phone_addiction_dataset.csv"
    )

    # Train Regression Models
    results, models, X_train, X_test, y_train, y_test = (
        train_regression_models(df)
    )

    # Display Results
    print("\nREGRESSION MODEL COMPARISON")

    print(results.to_string(index=False))
