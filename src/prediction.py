
import pandas as pd
import joblib
from pathlib import Path

from src.feature_engineering import (
    create_features,
    get_feature_thresholds
)


# ------------------------------------------
# 1. LOAD SAVED MODELS
# ------------------------------------------

def load_saved_models():

    regression_path = Path(
        "saved_models/tuning/best_regression_model.pkl"
    )

    classification_path = Path(
        "saved_models/tuning/best_classification_model.pkl"
    )

    if not regression_path.exists():
        raise FileNotFoundError(
            "Regression model not found. Run hyperparameter tuning."
        )

    if not classification_path.exists():
        raise FileNotFoundError(
            "Classification model not found. Run hyperparameter tuning."
        )

    regression_model = joblib.load(regression_path)
    classification_model = joblib.load(classification_path)

    return regression_model, classification_model


# ------------------------------------------
# 2. GET TRAINING THRESHOLDS
# ------------------------------------------

def load_training_thresholds():

    dataset_path = Path(
        "data/phone_addiction_dataset.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            "Training dataset not found in data folder."
        )

    training_df = pd.read_csv(dataset_path)

    training_df.columns = (
        training_df.columns.str.strip().str.lower()
    )

    training_df = training_df.drop_duplicates()

    return get_feature_thresholds(training_df)


# ------------------------------------------
# 3. PREPARE USER INPUT
# ------------------------------------------

def prepare_input(input_data):

    input_df = pd.DataFrame([input_data])

    input_df.columns = (
        input_df.columns.str.strip().str.lower()
    )

    # Use the same thresholds calculated from training data
    thresholds = load_training_thresholds()

    # Apply feature engineering
    input_df = create_features(
        input_df,
        thresholds=thresholds
    )

    # Remove columns excluded during model training
    drop_columns = [
        "name",
        "user_id",
        "id",
        "location",
        "addiction_level",
        "addiction_category"
    ]

    input_df = input_df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    return input_df


# ------------------------------------------
# 4. MAKE PREDICTIONS
# ------------------------------------------

def predict_addiction(input_data):

    regression_model, classification_model = (
        load_saved_models()
    )

    processed_input = prepare_input(input_data)

    # Regression prediction
    addiction_score = regression_model.predict(
        processed_input
    )[0]

    addiction_score = max(
        1,
        min(10, float(addiction_score))
    )

    # Classification prediction
    addiction_category = classification_model.predict(
        processed_input
    )[0]

    return {
        "Addiction Score": round(addiction_score, 2),
        "Addiction Category": str(addiction_category)
    }


# ------------------------------------------
# 5. MAIN EXECUTION
# ------------------------------------------

if __name__ == "__main__":

    sample_input = {
        "age": 22,
        "gender": "Female",
        "daily_usage_hours": 8.0,
        "sleep_hours": 6.0,
        "interllectual_performance": 65,
        "social_interactions": 3,
        "exercise_hours": 1.0,
        "anxiety_level": 7,
        "depression_level": 5,
        "self_esteem": 4,
        "screen_time_before_bed": 2.0,
        "phone_checks_per_day": 90,
        "apps_used_daily": 25,
        "time_on_social_media": 3.0,
        "time_on_gaming": 2.0,
        "time_on_education": 1.0,
        "family_communication": 4,
        "weekend_usage_hours": 9.0,
        "phone_usage_purpose": "Entertainment",
        "location": "Urban"
    }

    result = predict_addiction(sample_input)

    print("\nMOBILE ADDICTION PREDICTION")

    for key, value in result.items():
        print(f"{key}: {value}")
