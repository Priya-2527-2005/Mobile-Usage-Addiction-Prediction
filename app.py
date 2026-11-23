
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Mobile Usage Addiction Prediction",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Usage Addiction Prediction")
st.write(
    "Enter the details below to predict the mobile usage "
    "addiction score."
)

st.info(
    "This application uses the trained Random Forest Regression "
    "model developed in Sprint 3."
)

# --------------------------------------------------
# 2. LOAD SAVED MODEL FILES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_artifacts():

    model = joblib.load(
        MODEL_DIR / "final_random_forest_model.joblib"
    )

    selector = joblib.load(
        MODEL_DIR / "rfe_selector.joblib"
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessing_transformer.joblib"
    )

    return model, selector, preprocessor


try:
    model, selector, preprocessor = load_artifacts()
    st.success("Model files loaded successfully!")

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# --------------------------------------------------
# 3. USER INPUT SECTION
# --------------------------------------------------

st.header("Enter User Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Personal Information")

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

        intellectual_performance = st.number_input(
            "Intellectual Performance",
            min_value=0.0,
            value=70.0
        )

        social_interactions = st.number_input(
            "Social Interactions",
            min_value=0,
            value=5
        )

        family_communication = st.number_input(
            "Family Communication",
            min_value=1,
            max_value=10,
            value=5
        )

    with col2:

        st.subheader("Lifestyle Information")

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=7.0
        )

        exercise_hours = st.number_input(
            "Exercise Hours",
            min_value=0.0,
            max_value=24.0,
            value=1.0
        )

        anxiety_level = st.number_input(
            "Anxiety Level",
            min_value=1,
            max_value=10,
            value=5
        )

        depression_level = st.number_input(
            "Depression Level",
            min_value=1,
            max_value=10,
            value=5
        )

        self_esteem = st.number_input(
            "Self Esteem",
            min_value=1,
            max_value=10,
            value=5
        )

    st.divider()

    st.subheader("Mobile Usage Information")

    col3, col4 = st.columns(2)

    with col3:

        daily_usage_hours = st.number_input(
            "Daily Usage Hours",
            min_value=0.0,
            max_value=24.0,
            value=6.0
        )

        weekend_usage_hours = st.number_input(
            "Weekend Usage Hours",
            min_value=0.0,
            max_value=24.0,
            value=7.0
        )

        screen_time_before_bed = st.number_input(
            "Screen Time Before Bed",
            min_value=0.0,
            max_value=24.0,
            value=1.0
        )

        phone_checks_per_day = st.number_input(
            "Phone Checks Per Day",
            min_value=0,
            value=50
        )

    with col4:

        apps_used_daily = st.number_input(
            "Apps Used Daily",
            min_value=0,
            value=10
        )

        time_on_social_media = st.number_input(
            "Time on Social Media",
            min_value=0.0,
            max_value=24.0,
            value=2.0
        )

        time_on_gaming = st.number_input(
            "Time on Gaming",
            min_value=0.0,
            max_value=24.0,
            value=1.0
        )

        time_on_education = st.number_input(
            "Time on Education",
            min_value=0.0,
            max_value=24.0,
            value=1.0
        )

    phone_usage_purpose = st.selectbox(
        "Main Phone Usage Purpose",
        [
            "Browsing",
            "Education",
            "Gaming",
            "Other",
            "Social Media"
        ]
    )

    submit = st.form_submit_button(
        "Predict Addiction Level",
        use_container_width=True
    )


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

if submit:

    try:

        # Original input features
        input_data = {

            "age": age,
            "gender": gender,
            "daily_usage_hours": daily_usage_hours,
            "sleep_hours": sleep_hours,
            "interllectual_performance":
                intellectual_performance,
            "social_interactions": social_interactions,
            "exercise_hours": exercise_hours,
            "anxiety_level": anxiety_level,
            "depression_level": depression_level,
            "self_esteem": self_esteem,
            "screen_time_before_bed":
                screen_time_before_bed,
            "phone_checks_per_day": phone_checks_per_day,
            "apps_used_daily": apps_used_daily,
            "time_on_social_media": time_on_social_media,
            "time_on_gaming": time_on_gaming,
            "time_on_education": time_on_education,
            "phone_usage_purpose": phone_usage_purpose,
            "family_communication": family_communication,
            "weekend_usage_hours": weekend_usage_hours

        }

        input_df = pd.DataFrame([input_data])

        # Handle division by zero
        safe_usage = (
            daily_usage_hours
            if daily_usage_hours != 0
            else np.nan
        )

        # Ratio features
        input_df["social_media_ratio"] = (
            time_on_social_media / safe_usage
        )

        input_df["gaming_ratio"] = (
            time_on_gaming / safe_usage
        )

        input_df["education_ratio"] = (
            time_on_education / safe_usage
        )

        # Replace infinite and missing ratio values
        ratio_columns = [
            "social_media_ratio",
            "gaming_ratio",
            "education_ratio"
        ]

        input_df[ratio_columns] = (
            input_df[ratio_columns]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

        # Total entertainment hours
        input_df["total_entertainment_hours"] = (
            time_on_social_media + time_on_gaming
        )

        # Total mobile activity
        input_df["total_mobile_activity"] = (
            time_on_social_media
            + time_on_gaming
            + time_on_education
        )

        # Average usage hours
        input_df["average_usage_hours"] = (
            daily_usage_hours + weekend_usage_hours
        ) / 2

        # Indicator features
        input_df["high_screen_time"] = (
            1 if daily_usage_hours >= 6 else 0
        )

        input_df["low_sleep"] = (
            1 if sleep_hours < 7 else 0
        )

        input_df["high_bedtime_usage"] = (
            1 if screen_time_before_bed >= 2 else 0
        )

        # Match Sprint 3 preprocessing column order
        input_df = input_df.reindex(
            columns=preprocessor.feature_names_in_
        )

        # --------------------------------------------------
        # 5. PREPROCESSING
        # --------------------------------------------------

        processed_data = preprocessor.transform(input_df)

        # --------------------------------------------------
        # 6. FEATURE SELECTION USING RFE
        # --------------------------------------------------

        selected_data = selector.transform(processed_data)

        # --------------------------------------------------
        # 7. PREDICTION
        # --------------------------------------------------

        prediction = model.predict(selected_data)[0]

        # --------------------------------------------------
        # 8. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("Prediction Result")

        st.metric(
            label="Predicted Addiction Score",
            value=f"{prediction:.2f} / 10"
        )

        # Sprint 2 classification thresholds
        if prediction <= 3:

            st.success("Addiction Level: LOW")

        elif prediction <= 7:

            st.warning("Addiction Level: MEDIUM")

        else:

            st.error("Addiction Level: HIGH")

        st.caption(
            "The LOW / MEDIUM / HIGH labels use the "
            "thresholds from Sprint 2 (<=3, <=7, >7). "
            "The model itself predicts a continuous score."
        )

        st.info(
            "This prediction is for educational purposes "
            "and is not a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
