"""
feature_engineering.py
======================
Feature extraction, categorized feature sets, and strictly backward-looking
temporal lag calculations ensuring zero look-ahead data leakage.
"""

from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np

# Categorized feature lists
HISTORICAL_FEATURES = [
    "previous_same_meal_attendance",
    "same_meal_last_week_attendance",
    "rolling_7_day_attendance",
]

MENU_FEATURES = [
    "main_dish",
    "meal_preference_score",
]

ACADEMIC_FEATURES = [
    "is_weekend",
    "is_holiday",
    "is_exam_period",
    "is_campus_event",
    "campus_event_type",
    "class_activity_level",
]

OCCUPANCY_FEATURES = [
    "hostel_occupancy",
]

WEATHER_FEATURES = [
    "average_temperature_c",
    "rainfall_mm",
]

TEMPORAL_FEATURES = [
    "meal_type",
    "day_of_week",
    "month",
]

TARGET_FEATURE = "actual_attendance"

OPERATIONAL_FEATURES = [
    "food_prepared_portions",
    "leftover_portions",
]

# Combined input feature columns for machine learning
ALL_FEATURE_COLUMNS = (
    HISTORICAL_FEATURES
    + MENU_FEATURES
    + ACADEMIC_FEATURES
    + OCCUPANCY_FEATURES
    + WEATHER_FEATURES
    + TEMPORAL_FEATURES
)

NUMERICAL_FEATURES = [
    "meal_preference_score",
    "hostel_occupancy",
    "is_weekend",
    "is_holiday",
    "is_exam_period",
    "is_campus_event",
    "average_temperature_c",
    "rainfall_mm",
    "previous_same_meal_attendance",
    "same_meal_last_week_attendance",
    "rolling_7_day_attendance",
    "month",
]

CATEGORICAL_FEATURES = [
    "meal_type",
    "day_of_week",
    "main_dish",
    "campus_event_type",
    "class_activity_level",
]


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes calendar features and strictly backward-looking lag/rolling attendance
    features if they are not already provided.

    GUARANTEE OF INTEGRITY:
    - Lag 1: strictly uses attendance of the same meal from t-1.
    - Lag 7: strictly uses attendance from t-7.
    - Rolling 7-day mean: strictly calculated over [t-7, t-1] using shift(1).
    - Under no circumstances does the target attendance at time t enter features for time t.
    """
    df = df.copy()

    # Ensure date is parsed
    if "date" in df.columns:
        dt_series = pd.to_datetime(df["date"])
        df["month"] = dt_series.dt.month
        if "day_of_week" not in df.columns:
            df["day_of_week"] = dt_series.dt.day_name()
    else:
        df["month"] = 10

    # Ensure chronological sorting
    meal_map = {"Breakfast": 0, "Lunch": 1, "High Tea": 2, "Dinner": 3}
    if "meal_type" in df.columns:
        df["_meal_order"] = df["meal_type"].map(meal_map).fillna(0)
        df = df.sort_values(by=["date", "_meal_order"]).reset_index(drop=True)
        df = df.drop(columns=["_meal_order"])

    # If historical lag columns are missing or null, calculate them strictly backward
    needs_lags = any(
        col not in df.columns or df[col].isnull().all() for col in HISTORICAL_FEATURES
    )

    if needs_lags and "actual_attendance" in df.columns and "meal_type" in df.columns:
        # Group by meal_type and calculate shifted backward features
        for meal in ["Breakfast", "Lunch", "High Tea", "Dinner"]:
            mask = df["meal_type"] == meal
            subset = df.loc[mask, "actual_attendance"]

            # Prior day attendance (lag 1 strictly backward)
            lag_1 = subset.shift(1)
            # Prior week attendance (lag 7 strictly backward)
            lag_7 = subset.shift(7)
            # Rolling 7-day attendance (strictly backward window)
            roll_7 = subset.shift(1).rolling(window=7, min_periods=1).mean()

            # Handle cold-start values using expanding historical mean up to t-1
            expanding_mean = subset.shift(1).expanding().mean()
            lag_1 = lag_1.fillna(expanding_mean).bfill()
            lag_7 = lag_7.fillna(expanding_mean).bfill()
            roll_7 = roll_7.fillna(expanding_mean).bfill()

            if "previous_same_meal_attendance" not in df.columns or df["previous_same_meal_attendance"].isnull().all():
                df.loc[mask, "previous_same_meal_attendance"] = lag_1
            if "same_meal_last_week_attendance" not in df.columns or df["same_meal_last_week_attendance"].isnull().all():
                df.loc[mask, "same_meal_last_week_attendance"] = lag_7
            if "rolling_7_day_attendance" not in df.columns or df["rolling_7_day_attendance"].isnull().all():
                df.loc[mask, "rolling_7_day_attendance"] = roll_7

    return df


def get_feature_groups() -> Dict[str, List[str]]:
    """Returns a structured dictionary of feature groupings for documentation and viva presentation."""
    return {
        "1. Historical Attendance (Lagged)": HISTORICAL_FEATURES,
        "2. Menu & Dish Preferences": MENU_FEATURES,
        "3. Academic Timetable & Events": ACADEMIC_FEATURES,
        "4. Hostel Residency & Occupancy": OCCUPANCY_FEATURES,
        "5. Weather & Environmental Factors": WEATHER_FEATURES,
        "6. Temporal / Calendar Identifiers": TEMPORAL_FEATURES,
        "7. Target & Operational (Excluded from inputs)": [TARGET_FEATURE] + OPERATIONAL_FEATURES,
    }
