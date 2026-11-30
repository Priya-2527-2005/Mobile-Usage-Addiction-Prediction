
# Import pandas for dataset handling
import pandas as pd

# Import numpy for numerical operations
import numpy as np

# Import joblib to save trained models
import joblib

# Import time to calculate tuning time
import time

# Import Path to create folders
from pathlib import Path

# Import GridSearchCV
from sklearn.model_selection import GridSearchCV

# Import RandomizedSearchCV
from sklearn.model_selection import RandomizedSearchCV

# Import train_test_split
from sklearn.model_selection import train_test_split

# Import cross_val_score
from sklearn.model_selection import cross_val_score

# Import Pipeline
from sklearn.pipeline import Pipeline

# Import Random Forest Regressor and Classifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

# Import regression evaluation metrics
from sklearn.metrics import mean_squared_error, r2_score

# Import classification evaluation metric
from sklearn.metrics import accuracy_score

# Import preprocessing function
from src.preprocessing import create_preprocessor

# Import feature engineering function
from src.feature_engineering import create_features

# Import Optuna
import optuna


# Create output folders
Path("saved_models/tuning").mkdir(
    parents=True,
    exist_ok=True
)

Path("reports/tuning").mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------
# COMMON FUNCTION TO PREPARE DATA
# ------------------------------------------

def prepare_data(df):

    # Create dataset copy
    df = df.copy()

    # Convert column names to lowercase
    df.columns = df.columns.str.lower()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Create engineered features
    df = create_features(df)

    # Remove unwanted columns
    drop_columns = [
        "name",
        "user_id",
        "id",
        "location"
    ]

    # Return cleaned dataset
    return df.drop(
        columns=[
            col for col in drop_columns
            if col in df.columns
        ]
    )


# ------------------------------------------
# 1. REGRESSION HYPERPARAMETER TUNING
# ------------------------------------------

def tune_regression(df):

    print("\nREGRESSION HYPERPARAMETER TUNING")

    # Prepare dataset
    df = prepare_data(df)

    # Separate features and target
    X = df.drop(columns=["addiction_level"])
    y = df["addiction_level"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create Random Forest pipeline
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("model", RandomForestRegressor(
            random_state=42,
            n_jobs=1
        ))
    ])

    # Define hyperparameter search space
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2]
    }

    # ----------------------------------
    # GRID SEARCH CV
    # ----------------------------------

    print("\nRunning GridSearchCV...")

    start = time.time()

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1
    )

    # Train GridSearchCV
    grid_search.fit(X_train, y_train)

    grid_time = time.time() - start

    # Get best GridSearch model
    grid_model = grid_search.best_estimator_

    # ----------------------------------
    # RANDOMIZED SEARCH CV
    # ----------------------------------

    print("\nRunning RandomizedSearchCV...")

    start = time.time()

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=10,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=-1
    )

    # Train RandomizedSearchCV
    random_search.fit(X_train, y_train)

    random_time = time.time() - start

    # Get best RandomizedSearch model
    random_model = random_search.best_estimator_

    # ----------------------------------
    # OPTUNA TUNING
    # ----------------------------------

    print("\nRunning Optuna...")

    # Define Optuna objective function
    def objective(trial):

        # Suggest hyperparameters
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 200
            ),

            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 10, 20]
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 10
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),

            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt"]
            )
        }

        # Create model pipeline
        optuna_pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X_train)),
            ("model", RandomForestRegressor(
                random_state=42,
                n_jobs=1,
                **params
            ))
        ])

        # Calculate cross-validation R2
        scores = cross_val_score(
            optuna_pipeline,
            X_train,
            y_train,
            cv=3,
            scoring="r2",
            n_jobs=-1
        )

        # Return average score
        return scores.mean()

    # Create Optuna study
    study = optuna.create_study(
        direction="maximize"
    )

    # Optimize hyperparameters
    study.optimize(
        objective,
        n_trials=10
    )

    # Create final Optuna pipeline
    optuna_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("model", RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **study.best_params
        ))
    ])

    # Train final Optuna model
    optuna_pipeline.fit(X_train, y_train)

    # ----------------------------------
    # COMPARE TUNING RESULTS
    # ----------------------------------

    tuning_results = []

    models = {
        "GridSearchCV": (
            grid_model,
            grid_search.best_params_,
            grid_search.best_score_,
            grid_time
        ),

        "RandomizedSearchCV": (
            random_model,
            random_search.best_params_,
            random_search.best_score_,
            random_time
        ),

        "Optuna": (
            optuna_pipeline,
            study.best_params,
            study.best_value,
            None
        )
    }

    # Evaluate every tuned model
    for name, values in models.items():

        model = values[0]

        # Predict test data
        predictions = model.predict(X_test)

        # Calculate test metrics
        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        tuning_results.append({
            "Method": name,
            "CV R2": values[2],
            "Test RMSE": rmse,
            "Test R2": r2,
            "Best Parameters": str(values[1]),
            "Tuning Time": values[3]
        })

    # Create results dataframe
    results_df = pd.DataFrame(tuning_results)

    # Save results
    results_df.to_csv(
        "reports/tuning/regression_tuning_results.csv",
        index=False
    )

    # Select best model based on CV R2
    best_method = max(
        models,
        key=lambda name: models[name][2]
    )

    best_model = models[best_method][0]

    # Save best regression model
    joblib.dump(
        best_model,
        "saved_models/tuning/best_regression_model.pkl"
    )

    print("\nBest Regression Tuning Method:", best_method)

    return results_df, best_model


# ------------------------------------------
# 2. CLASSIFICATION HYPERPARAMETER TUNING
# ------------------------------------------

def tune_classification(df):

    print("\nCLASSIFICATION HYPERPARAMETER TUNING")

    # Prepare dataset
    df = prepare_data(df)

    # Convert numeric target into categories
    df["addiction_category"] = pd.cut(
        df["addiction_level"],
        bins=[0, 4, 7, 10.000001],
        labels=["Low", "Medium", "High"],
        right=False
    )

    # Remove rows with missing target category
    df = df.dropna(
        subset=["addiction_category"]
    )

    # Separate features and target
    X = df.drop(
        columns=["addiction_level", "addiction_category"]
    )

    y = df["addiction_category"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create Random Forest classification pipeline
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("model", RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ))
    ])

    # Define parameter search space
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2]
    }

    # ----------------------------------
    # GRID SEARCH CV
    # ----------------------------------

    print("\nRunning Classification GridSearchCV...")

    start = time.time()

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    grid_time = time.time() - start

    grid_model = grid_search.best_estimator_

    # ----------------------------------
    # RANDOMIZED SEARCH CV
    # ----------------------------------

    print("\nRunning Classification RandomizedSearchCV...")

    start = time.time()

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=10,
        cv=3,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    random_time = time.time() - start

    random_model = random_search.best_estimator_

    # ----------------------------------
    # OPTUNA CLASSIFICATION
    # ----------------------------------

    print("\nRunning Classification Optuna...")

    def objective(trial):

        # Suggest model parameters
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 200
            ),

            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 10, 20]
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 10
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),

            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt"]
            )
        }

        # Create pipeline
        optuna_pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X_train)),
            ("model", RandomForestClassifier(
                random_state=42,
                n_jobs=1,
                **params
            ))
        ])

        # Calculate cross-validation accuracy
        scores = cross_val_score(
            optuna_pipeline,
            X_train,
            y_train,
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )

        return scores.mean()

    # Create Optuna study
    study = optuna.create_study(
        direction="maximize"
    )

    # Search for best parameters
    study.optimize(
        objective,
        n_trials=10
    )

    # Build final Optuna pipeline
    optuna_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("model", RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **study.best_params
        ))
    ])

    # Train final Optuna model
    optuna_pipeline.fit(X_train, y_train)

    # ----------------------------------
    # COMPARE CLASSIFICATION RESULTS
    # ----------------------------------

    tuning_results = []

    models = {
        "GridSearchCV": (
            grid_model,
            grid_search.best_params_,
            grid_search.best_score_,
            grid_time
        ),

        "RandomizedSearchCV": (
            random_model,
            random_search.best_params_,
            random_search.best_score_,
            random_time
        ),

        "Optuna": (
            optuna_pipeline,
            study.best_params,
            study.best_value,
            None
        )
    }

    # Evaluate all tuned models
    for name, values in models.items():

        model = values[0]

        # Predict test data
        predictions = model.predict(X_test)

        # Calculate test accuracy
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        tuning_results.append({
            "Method": name,
            "CV Accuracy": values[2],
            "Test Accuracy": accuracy,
            "Best Parameters": str(values[1]),
            "Tuning Time": values[3]
        })

    # Create results dataframe
    results_df = pd.DataFrame(tuning_results)

    # Save results
    results_df.to_csv(
        "reports/tuning/classification_tuning_results.csv",
        index=False
    )

    # Select best method based on CV accuracy
    best_method = max(
        models,
        key=lambda name: models[name][2]
    )

    best_model = models[best_method][0]

    # Save best classification model
    joblib.dump(
        best_model,
        "saved_models/tuning/best_classification_model.pkl"
    )

    print("\nBest Classification Tuning Method:", best_method)

    return results_df, best_model


# ------------------------------------------
# MAIN EXECUTION
# ------------------------------------------

if __name__ == "__main__":

    # Load original dataset
    df = pd.read_csv(
        "data/phone_addiction_dataset.csv"
    )

    # Run regression tuning
    regression_results, best_regression = (
        tune_regression(df)
    )

    # Display regression results
    print("\nREGRESSION TUNING RESULTS")

    print(regression_results.to_string(index=False))

    # Run classification tuning
    classification_results, best_classification = (
        tune_classification(df)
    )

    # Display classification results
    print("\nCLASSIFICATION TUNING RESULTS")

    print(classification_results.to_string(index=False))

    print("\nHyperparameter tuning completed successfully!")
