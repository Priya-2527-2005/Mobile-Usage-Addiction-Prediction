
import streamlit as st
from src.prediction import predict_addiction


# ------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------

st.set_page_config(
    page_title="Mobile Addiction Prediction",
    page_icon="📱",
    layout="wide"
)


# ------------------------------------------
# 2. APPLICATION TITLE
# ------------------------------------------

st.title("📱 Mobile Usage Addiction Prediction")

st.write(
    "Predict your mobile usage addiction level "
    "based on your daily habits and lifestyle."
)

st.divider()


# ------------------------------------------
# 3. USER INPUT FORM
# ------------------------------------------

with st.form("addiction_form"):

    st.header("Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age", 10, 100, 22
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

        location = st.selectbox(
            "Location",
            ["Urban", "Rural", "Suburban"]
        )

        phone_usage_purpose = st.selectbox(
            "Phone Usage Purpose",
            [
                "Entertainment",
                "Education",
                "Communication",
                "Work",
                "Other"
            ]
        )

    with col2:
        daily_usage_hours = st.number_input(
            "Daily Usage Hours",
            0.0, 24.0, 8.0
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            0.0, 24.0, 6.0
        )

        weekend_usage_hours = st.number_input(
            "Weekend Usage Hours",
            0.0, 24.0, 9.0
        )

        screen_time_before_bed = st.number_input(
            "Screen Time Before Bed",
            0.0, 24.0, 2.0
        )

    st.divider()

    st.header("Lifestyle and Behaviour")

    col3, col4 = st.columns(2)

    with col3:
        interllectual_performance = st.number_input(
            "Intellectual Performance",
            0, 100, 65
        )

        social_interactions = st.number_input(
            "Social Interactions",
            0, 100, 3
        )

        exercise_hours = st.number_input(
            "Exercise Hours",
            0.0, 24.0, 1.0
        )

        family_communication = st.number_input(
            "Family Communication",
            0, 10, 4
        )

    with col4:
        anxiety_level = st.slider(
            "Anxiety Level", 0, 10, 7
        )

        depression_level = st.slider(
            "Depression Level", 0, 10, 5
        )

        self_esteem = st.slider(
            "Self Esteem", 0, 10, 4
        )

    st.divider()

    st.header("Mobile Usage Details")

    col5, col6 = st.columns(2)

    with col5:
        phone_checks_per_day = st.number_input(
            "Phone Checks Per Day",
            0, 1000, 90
        )

        apps_used_daily = st.number_input(
            "Apps Used Daily",
            0, 500, 25
        )

        time_on_social_media = st.number_input(
            "Time on Social Media",
            0.0, 24.0, 3.0
        )

    with col6:
        time_on_gaming = st.number_input(
            "Time on Gaming",
            0.0, 24.0, 2.0
        )

        time_on_education = st.number_input(
            "Time on Education",
            0.0, 24.0, 1.0
        )

    submitted = st.form_submit_button(
        "Predict Addiction",
        use_container_width=True
    )


# ------------------------------------------
# 4. PREDICTION
# ------------------------------------------

if submitted:

    input_data = {
        "age": age,
        "gender": gender,
        "location": location,
        "phone_usage_purpose": phone_usage_purpose,
        "daily_usage_hours": daily_usage_hours,
        "sleep_hours": sleep_hours,
        "weekend_usage_hours": weekend_usage_hours,
        "screen_time_before_bed": screen_time_before_bed,
        "interllectual_performance": interllectual_performance,
        "social_interactions": social_interactions,
        "exercise_hours": exercise_hours,
        "family_communication": family_communication,
        "anxiety_level": anxiety_level,
        "depression_level": depression_level,
        "self_esteem": self_esteem,
        "phone_checks_per_day": phone_checks_per_day,
        "apps_used_daily": apps_used_daily,
        "time_on_social_media": time_on_social_media,
        "time_on_gaming": time_on_gaming,
        "time_on_education": time_on_education
    }

    try:

        with st.spinner("Predicting addiction level..."):

            result = predict_addiction(input_data)

        st.divider()

        st.header("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Addiction Score",
                result["Addiction Score"]
            )

        with result_col2:
            st.metric(
                "Addiction Category",
                result["Addiction Category"]
            )

        category = result["Addiction Category"]

        if category == "High":

            st.error(
                "High addiction category predicted. "
                "Consider reviewing your mobile usage habits."
            )

        elif category == "Medium":

            st.warning(
                "Medium addiction category predicted. "
                "Monitor your mobile usage habits."
            )

        else:

            st.success(
                "Low addiction category predicted."
            )

        st.caption(
            "This prediction is for educational purposes "
            "and is not a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
