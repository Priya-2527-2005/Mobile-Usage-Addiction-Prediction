
import streamlit as st
import pandas as pd
import streamlit.components.v1 as components

from pathlib import Path
from datetime import datetime
from src.prediction import predict_addiction


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Mobile Usage Addiction Prediction",
    page_icon="📱",
    layout="wide"
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "phone_addiction_dataset.csv"

LOG_FILE = BASE_DIR / "reports" / "inference_logs.csv"

DRIFT_REPORT = (
    BASE_DIR / "reports" / "drift" / "data_drift_report.html"
)


# --------------------------------------------------
# LOAD DATASET FOR INPUT OPTIONS AND RANGES
# --------------------------------------------------

@st.cache_data
def load_dataset():
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)

    return pd.DataFrame()


dataset = load_dataset()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_column_data(column_name):

    if dataset.empty:
        return None

    columns = {
        str(column).lower(): column
        for column in dataset.columns
    }

    actual_column = columns.get(column_name.lower())

    if actual_column is None:
        return None

    return dataset[actual_column]


def get_numeric_settings(column_name, default_min, default_max, default_value):

    column_data = get_column_data(column_name)

    if column_data is not None:

        numeric_data = pd.to_numeric(
            column_data,
            errors="coerce"
        ).dropna()

        if not numeric_data.empty:

            minimum = float(numeric_data.min())
            maximum = float(numeric_data.max())
            default = float(numeric_data.median())

            if minimum == maximum:
                maximum = minimum + 1

            return minimum, maximum, default

    return default_min, default_max, default_value


def get_category_options(column_name, fallback_options):

    column_data = get_column_data(column_name)

    if column_data is not None:

        options = (
            column_data.dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if options:
            return sorted(options)

    return fallback_options


def log_prediction(input_data, prediction):

    LOG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_data = input_data.copy()

    log_data.update(prediction)

    log_data["Prediction_Time"] = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    new_record = pd.DataFrame([log_data])

    if LOG_FILE.exists():

        old_records = pd.read_csv(LOG_FILE)

        updated_records = pd.concat(
            [old_records, new_record],
            ignore_index=True
        )

    else:

        updated_records = new_record

    updated_records.to_csv(
        LOG_FILE,
        index=False
    )


def numeric_input(label, column_name, default_min, default_max, default_value):

    minimum, maximum, default = get_numeric_settings(
        column_name,
        default_min,
        default_max,
        default_value
    )

    return st.number_input(
        label,
        min_value=float(minimum),
        max_value=float(maximum),
        value=float(default),
        step=0.1
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📱 Project Information")

st.sidebar.write(
    "Mobile Usage Addiction Prediction"
)

st.sidebar.divider()

st.sidebar.subheader("Machine Learning Models")

st.sidebar.write("Regression: Random Forest")

st.sidebar.write("Classification: Logistic Regression")

st.sidebar.divider()

st.sidebar.subheader("MLOps Tools")

st.sidebar.write("Data Versioning: DVC")

st.sidebar.write("Experiment Tracking: MLflow")

st.sidebar.write("Model Serialization: Pickle")

st.sidebar.write("Application: Streamlit")

st.sidebar.write("Containerization: Docker")

st.sidebar.write("Deployment: Streamlit Cloud")

st.sidebar.divider()

if LOG_FILE.exists():

    try:
        total_predictions = len(pd.read_csv(LOG_FILE))
    except Exception:
        total_predictions = 0

else:
    total_predictions = 0

st.sidebar.metric(
    "Total Predictions",
    total_predictions
)


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.title("📱 Mobile Usage Addiction Prediction")

st.write(
    "Predict mobile usage addiction score and category "
    "using Machine Learning models."
)

st.divider()


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "Live Inference",
    "Model Lineage & Performance",
    "Data Drift & Monitoring"
])


# ==================================================
# TAB 1: LIVE INFERENCE
# ==================================================

with tab1:

    st.header("Live Addiction Prediction")

    st.write(
        "Enter the user's mobile usage and lifestyle details "
        "to predict the addiction score and category."
    )

    with st.form("prediction_form"):

        st.subheader("Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            age = numeric_input(
                "Age",
                "age",
                10,
                100,
                22
            )

        with col2:

            gender_options = get_category_options(
                "gender",
                ["Female", "Male", "Other"]
            )

            gender = st.selectbox(
                "Gender",
                gender_options
            )

        with col3:

            location_options = get_category_options(
                "location",
                ["Urban", "Rural", "Suburban"]
            )

            location = st.selectbox(
                "Location",
                location_options
            )

        st.divider()

        st.subheader("Mobile Usage Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            daily_usage_hours = numeric_input(
                "Daily Usage Hours",
                "daily_usage_hours",
                0,
                24,
                6
            )

        with col2:

            phone_checks_per_day = numeric_input(
                "Phone Checks Per Day",
                "phone_checks_per_day",
                0,
                1000,
                50
            )

        with col3:

            apps_used_daily = numeric_input(
                "Apps Used Daily",
                "apps_used_daily",
                0,
                100,
                10
            )

        col1, col2, col3 = st.columns(3)

        with col1:

            time_on_social_media = numeric_input(
                "Time on Social Media",
                "time_on_social_media",
                0,
                24,
                2
            )

        with col2:

            time_on_gaming = numeric_input(
                "Time on Gaming",
                "time_on_gaming",
                0,
                24,
                1
            )

        with col3:

            time_on_education = numeric_input(
                "Time on Education",
                "time_on_education",
                0,
                24,
                1
            )

        col1, col2 = st.columns(2)

        with col1:

            weekend_usage_hours = numeric_input(
                "Weekend Usage Hours",
                "weekend_usage_hours",
                0,
                24,
                7
            )

        with col2:

            purpose_options = get_category_options(
                "phone_usage_purpose",
                [
                    "Entertainment",
                    "Education",
                    "Communication",
                    "Work",
                    "Other"
                ]
            )

            phone_usage_purpose = st.selectbox(
                "Phone Usage Purpose",
                purpose_options
            )

        st.divider()

        st.subheader("Health and Lifestyle Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            sleep_hours = numeric_input(
                "Sleep Hours",
                "sleep_hours",
                0,
                24,
                7
            )

        with col2:

            exercise_hours = numeric_input(
                "Exercise Hours",
                "exercise_hours",
                0,
                24,
                1
            )

        with col3:

            screen_time_before_bed = numeric_input(
                "Screen Time Before Bed",
                "screen_time_before_bed",
                0,
                24,
                1
            )

        col1, col2, col3 = st.columns(3)

        with col1:

            anxiety_level = numeric_input(
                "Anxiety Level",
                "anxiety_level",
                0,
                10,
                5
            )

        with col2:

            depression_level = numeric_input(
                "Depression Level",
                "depression_level",
                0,
                10,
                5
            )

        with col3:

            self_esteem = numeric_input(
                "Self Esteem",
                "self_esteem",
                0,
                10,
                5
            )

        col1, col2 = st.columns(2)

        with col1:

            interllectual_performance = numeric_input(
                "Intellectual Performance",
                "interllectual_performance",
                0,
                10,
                5
            )

        with col2:

            social_interactions = numeric_input(
                "Social Interactions",
                "social_interactions",
                0,
                10,
                5
            )

        col1, col2 = st.columns(2)

        with col1:

            family_communication = numeric_input(
                "Family Communication",
                "family_communication",
                0,
                10,
                5
            )

        st.divider()

        predict_button = st.form_submit_button(
            "Predict Addiction",
            use_container_width=True
        )


    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if predict_button:

        input_data = {
            "age": age,
            "gender": gender,
            "daily_usage_hours": daily_usage_hours,
            "sleep_hours": sleep_hours,
            "interllectual_performance": interllectual_performance,
            "social_interactions": social_interactions,
            "exercise_hours": exercise_hours,
            "anxiety_level": anxiety_level,
            "depression_level": depression_level,
            "self_esteem": self_esteem,
            "screen_time_before_bed": screen_time_before_bed,
            "phone_checks_per_day": phone_checks_per_day,
            "apps_used_daily": apps_used_daily,
            "time_on_social_media": time_on_social_media,
            "time_on_gaming": time_on_gaming,
            "time_on_education": time_on_education,
            "family_communication": family_communication,
            "weekend_usage_hours": weekend_usage_hours,
            "phone_usage_purpose": phone_usage_purpose,
            "location": location
        }

        try:

            prediction = predict_addiction(input_data)

            addiction_score = prediction["Addiction Score"]

            addiction_category = prediction["Addiction Category"]

            log_prediction(
                input_data,
                prediction
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Addiction Score",
                    f"{addiction_score}/10"
                )

            with col2:

                st.metric(
                    "Addiction Category",
                    addiction_category
                )

            if str(addiction_category).lower() == "high":

                st.error(
                    "High Addiction Level: Consider reducing "
                    "mobile usage and improving daily habits."
                )

            elif str(addiction_category).lower() == "medium":

                st.warning(
                    "Medium Addiction Level: Maintain a healthy "
                    "balance in mobile usage."
                )

            else:

                st.success(
                    "Low Addiction Level: Keep maintaining "
                    "healthy mobile usage habits."
                )

        except Exception as error:

            st.error(
                f"Prediction Error: {error}"
            )


# ==================================================
# TAB 2: MODEL LINEAGE & PERFORMANCE
# ==================================================

with tab2:

    st.header("Model Lineage & Performance")

    st.write(
        "Evaluation metrics of trained Machine Learning models."
    )

    # REGRESSION MODEL

    st.subheader("Regression Model")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Algorithm",
            "Random Forest"
        )

    with col2:

        st.metric(
            "Test R² Score",
            "97.12%"
        )

    with col3:

        st.metric(
            "Cross Validation R²",
            "95.65%"
        )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "MAE",
            "0.161889"
        )

    with col2:

        st.metric(
            "RMSE",
            "0.276781"
        )

    st.divider()

    # CLASSIFICATION MODEL

    st.subheader("Classification Model")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Algorithm",
            "Logistic Regression"
        )

    with col2:

        st.metric(
            "Test Accuracy",
            "99.75%"
        )

    with col3:

        st.metric(
            "Cross Validation Accuracy",
            "99.31%"
        )

    st.divider()

    # MODEL COMPARISON TABLE

    st.subheader(
        "Regression vs Classification - Model Comparison"
    )

    comparison_data = pd.DataFrame({

        "Comparison": [
            "Problem Type",
            "Prediction Target",
            "Algorithm",
            "Test Performance",
            "Cross Validation",
            "Additional Metrics"
        ],

        "Regression Model": [
            "Regression",
            "Addiction Score",
            "Random Forest",
            "R² Score: 97.12%",
            "R² Score: 95.65%",
            "MAE: 0.161889 | RMSE: 0.276781"
        ],

        "Classification Model": [
            "Classification",
            "Addiction Category",
            "Logistic Regression",
            "Accuracy: 99.75%",
            "Accuracy: 99.31%",
            "Not Available"
        ]
    })

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Note: Regression and Classification use different "
        "evaluation metrics. R² Score and Accuracy should not "
        "be directly compared."
    )

    st.divider()

    # PERFORMANCE SUMMARY

    st.subheader("Model Performance Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            "Random Forest Regressor achieved a test "
            "R² score of 97.12%."
        )

    with col2:

        st.success(
            "Logistic Regression achieved a test "
            "accuracy of 99.75%."
        )

    st.divider()

    # MLOPS PIPELINE

    st.subheader("MLOps Pipeline")

    mlops_data = pd.DataFrame({

        "Component": [
            "Data Versioning",
            "Experiment Tracking",
            "Regression Model",
            "Classification Model",
            "Model Serialization",
            "Application",
            "Containerization",
            "Deployment"
        ],

        "Technology": [
            "DVC",
            "MLflow",
            "Random Forest",
            "Logistic Regression",
            "Pickle",
            "Streamlit",
            "Docker",
            "Streamlit Cloud"
        ]
    })

    st.dataframe(
        mlops_data,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TAB 3: DATA DRIFT & MONITORING
# ==================================================

with tab3:

    st.header("Data Drift & Monitoring")

    st.write(
        "Monitor data drift and track prediction activity."
    )

    st.subheader("Data Drift Report")

    if DRIFT_REPORT.exists():

        with open(
            DRIFT_REPORT,
            "r",
            encoding="utf-8"
        ) as file:

            drift_html = file.read()

        components.html(
            drift_html,
            height=650,
            scrolling=True
        )

        st.caption(
            "This is the saved reference-vs-current data drift "
            "report. It is not a live production drift calculation."
        )

    else:

        st.warning(
            "Data drift report not found. "
            "Please generate the Evidently report first."
        )

    st.divider()

    # PREDICTION MONITORING

    st.subheader("Prediction Monitoring")

    if LOG_FILE.exists():

        try:

            logs = pd.read_csv(LOG_FILE)

            total = len(logs)

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Predictions",
                    total
                )

            with col2:

                if "Addiction Score" in logs.columns:

                    average_score = pd.to_numeric(
                        logs["Addiction Score"],
                        errors="coerce"
                    ).mean()

                    st.metric(
                        "Average Addiction Score",
                        f"{average_score:.2f}" if pd.notna(average_score) else "N/A"
                    )

                else:

                    st.metric(
                        "Average Addiction Score",
                        "N/A"
                    )

            with col3:

                if "Addiction Category" in logs.columns:

                    high_count = (
                        logs["Addiction Category"]
                        .astype(str)
                        .str.lower()
                        .eq("high")
                        .sum()
                    )

                    st.metric(
                        "High Addiction Predictions",
                        int(high_count)
                    )

                else:

                    st.metric(
                        "High Addiction Predictions",
                        0
                    )

            st.divider()

            st.subheader("Recent Prediction Logs")

            st.dataframe(
                logs.tail(10).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

            csv_data = logs.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Logs",
                data=csv_data,
                file_name="inference_logs.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.error(
                f"Unable to load prediction logs: {error}"
            )

    else:

        st.info(
            "No prediction logs available yet. "
            "Make a prediction in the Live Inference tab first."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Mobile Usage Addiction Prediction | "
    "Machine Learning & MLOps Project"
)
