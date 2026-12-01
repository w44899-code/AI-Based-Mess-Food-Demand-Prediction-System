"""
data_validation.py
==================
Validates dataset integrity, schema compliance, missing values, duplicates,
and physical/operational domain boundaries for mess food demand datasets.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

EXPECTED_SCHEMA = {
    "date": "object",
    "day_of_week": "object",
    "meal_type": "object",
    "menu_items": "object",
    "main_dish": "object",
    "meal_preference_score": "float64",
    "hostel_occupancy": "int64",
    "is_weekend": "int64",
    "is_holiday": "int64",
    "is_exam_period": "int64",
    "is_campus_event": "int64",
    "campus_event_type": "object",
    "class_activity_level": "object",
    "average_temperature_c": "float64",
    "rainfall_mm": "float64",
    "actual_attendance": "int64",
}

VALID_MEAL_TYPES = {"Breakfast", "Lunch", "High Tea", "Dinner"}


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates a loaded DataFrame against domain constraints and returns a structured report.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to validate.

    Returns
    -------
    dict
        Comprehensive validation report containing:
        - is_valid (bool)
        - row_count (int)
        - synthetic_count (int)
        - real_count (int)
        - missing_columns (list)
        - missing_values (dict)
        - duplicate_meal_slots (int)
        - invalid_values (list of error strings)
        - warnings (list of warning strings)
    """
    report: Dict[str, Any] = {
        "is_valid": True,
        "row_count": len(df),
        "synthetic_count": 0,
        "real_count": 0,
        "missing_columns": [],
        "missing_values": {},
        "duplicate_meal_slots": 0,
        "invalid_values": [],
        "warnings": [],
    }

    if df.empty:
        report["is_valid"] = False
        report["invalid_values"].append("The dataset is empty.")
        return report

    # 1. Column presence check
    for col in EXPECTED_SCHEMA:
        if col not in df.columns:
            report["missing_columns"].append(col)
            report["is_valid"] = False

    # 2. Check synthetic vs real records
    if "is_synthetic" in df.columns:
        syn_count = int(df["is_synthetic"].sum())
        report["synthetic_count"] = syn_count
        report["real_count"] = len(df) - syn_count
    else:
        report["warnings"].append(
            "'is_synthetic' column not present; assuming records are unverified/real."
        )
        report["real_count"] = len(df)

    # 3. Missing values check
    missing_dict = df.isnull().sum().to_dict()
    report["missing_values"] = {k: int(v) for k, v in missing_dict.items() if v > 0}
    
    # Critical columns that must never be null
    critical_cols = ["date", "meal_type", "hostel_occupancy", "actual_attendance"]
    for c in critical_cols:
        if c in df.columns and df[c].isnull().any():
            report["is_valid"] = False
            report["invalid_values"].append(f"Critical column '{c}' contains null values.")

    # 4. Duplicate (date, meal_type) check
    if "date" in df.columns and "meal_type" in df.columns:
        dup_mask = df.duplicated(subset=["date", "meal_type"], keep=False)
        report["duplicate_meal_slots"] = int(dup_mask.sum())
        if report["duplicate_meal_slots"] > 0:
            report["warnings"].append(
                f"Found {report['duplicate_meal_slots']} duplicate date + meal_type occurrences."
            )

    # 5. Value boundary constraints
    if "meal_type" in df.columns:
        invalid_meals = set(df["meal_type"].dropna().unique()) - VALID_MEAL_TYPES
        if invalid_meals:
            report["is_valid"] = False
            report["invalid_values"].append(
                f"Invalid meal_type entries found: {invalid_meals}. Expected one of {VALID_MEAL_TYPES}."
            )

    if "actual_attendance" in df.columns:
        neg_att = (df["actual_attendance"] < 0).sum()
        if neg_att > 0:
            report["is_valid"] = False
            report["invalid_values"].append(
                f"Negative actual_attendance found in {neg_att} records."
            )

    if "hostel_occupancy" in df.columns:
        neg_occ = (df["hostel_occupancy"] < 0).sum()
        if neg_occ > 0:
            report["is_valid"] = False
            report["invalid_values"].append(
                f"Negative hostel_occupancy found in {neg_occ} records."
            )

    if "hostel_occupancy" in df.columns and "actual_attendance" in df.columns:
        # Warning if attendance strictly exceeds occupancy significantly
        exceeds = (df["actual_attendance"] > df["hostel_occupancy"] * 1.15).sum()
        if exceeds > 0:
            report["warnings"].append(
                f"{exceeds} records have attendance exceeding hostel occupancy by >15% (possible day scholar / guest surge)."
            )

    return report
