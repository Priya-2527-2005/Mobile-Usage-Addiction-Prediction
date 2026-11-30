
import pandas as pd
import numpy as np


def get_feature_thresholds(df):
    """Calculate thresholds from the training dataset."""
    return {
        "daily_usage_median": df["daily_usage_hours"].median(),
        "sleep_median": df["sleep_hours"].median(),
        "bedtime_median": df["screen_time_before_bed"].median()
    }


def create_features(df, thresholds=None):
    """Create the same engineered features for training and prediction."""
    df = df.copy()

    # Use supplied training thresholds, or calculate them from this dataset
    if thresholds is None:
        thresholds = get_feature_thresholds(df)

    daily_usage = df["daily_usage_hours"].replace(0, np.nan)

    df["social_media_ratio"] = (
        df["time_on_social_media"] / daily_usage
    ).fillna(0)

    df["gaming_ratio"] = (
        df["time_on_gaming"] / daily_usage
    ).fillna(0)

    df["education_ratio"] = (
        df["time_on_education"] / daily_usage
    ).fillna(0)

    df["total_entertainment_hours"] = (
        df["time_on_social_media"] + df["time_on_gaming"]
    )

    df["total_mobile_activity"] = (
        df["daily_usage_hours"]
        + df["phone_checks_per_day"]
        + df["apps_used_daily"]
    )

    df["average_usage_hours"] = (
        df["daily_usage_hours"] + df["weekend_usage_hours"]
    ) / 2

    df["high_screen_time"] = (
        df["daily_usage_hours"] > thresholds["daily_usage_median"]
    ).astype(int)

    df["low_sleep"] = (
        df["sleep_hours"] < thresholds["sleep_median"]
    ).astype(int)

    df["high_bedtime_usage"] = (
        df["screen_time_before_bed"] > thresholds["bedtime_median"]
    ).astype(int)

    return df
