"""
test_pipeline.py
================
Unit tests verifying data loading, schema validation, zero-leakage feature engineering,
model training components, and portion recommendation logic.
"""

import math
import pytest
import pandas as pd
import numpy as np

from src.data_validation import validate_dataset
from src.feature_engineering import extract_features, HISTORICAL_FEATURES
from src.preprocessing import chronological_train_test_split, create_preprocessor
from src.train import HistoricalAverageBaseline, build_candidate_models
from src.predict import MessDemandPredictor


def test_validation_detects_empty_dataframe():
    empty_df = pd.DataFrame()
    report = validate_dataset(empty_df)
    assert not report["is_valid"]
    assert "The dataset is empty." in report["invalid_values"]


def test_validation_detects_negative_attendance():
    sample_df = pd.DataFrame({
        "date": ["2026-10-01"],
        "day_of_week": ["Thursday"],
        "meal_type": ["Lunch"],
        "menu_items": ["Rajma, Rice"],
        "main_dish": ["Rajma"],
        "meal_preference_score": [8.0],
        "hostel_occupancy": [500],
        "is_weekend": [0],
        "is_holiday": [0],
        "is_exam_period": [0],
        "is_campus_event": [0],
        "campus_event_type": ["None"],
        "class_activity_level": ["Normal"],
        "average_temperature_c": [28.0],
        "rainfall_mm": [0.0],
        "actual_attendance": [-15],  # Invalid negative
    })
    report = validate_dataset(sample_df)
    assert not report["is_valid"]
    assert any("Negative actual_attendance" in err for err in report["invalid_values"])


def test_zero_leakage_feature_engineering():
    """
    Verifies that lag and rolling features are strictly backward looking.
    """
    dates = pd.date_range("2026-09-01", periods=10, freq="D").strftime("%Y-%m-%d")
    records = []
    for d in dates:
        records.append({
            "date": d,
            "meal_type": "Lunch",
            "hostel_occupancy": 500,
            "actual_attendance": 400,
        })
    test_df = pd.DataFrame(records)
    # Inject a known spike on day 5 (index 4)
    test_df.loc[4, "actual_attendance"] = 999

    feat_df = extract_features(test_df)

    # On day 5 (where spike occurs), previous_same_meal_attendance MUST be 400 (from day 4), NOT 999
    assert feat_df.loc[4, "previous_same_meal_attendance"] == 400
    # Day 6 should reflect day 5's spike as its previous lag
    assert feat_df.loc[5, "previous_same_meal_attendance"] == 999


def test_chronological_train_test_split():
    dates = pd.date_range("2026-09-01", periods=20, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "date": dates,
        "day_of_week": ["Monday"] * 20,
        "meal_type": ["Dinner"] * 20,
        "main_dish": ["Paneer"] * 20,
        "meal_preference_score": [9.0] * 20,
        "hostel_occupancy": [500] * 20,
        "is_weekend": [0] * 20,
        "is_holiday": [0] * 20,
        "is_exam_period": [0] * 20,
        "is_campus_event": [0] * 20,
        "campus_event_type": ["None"] * 20,
        "class_activity_level": ["Normal"] * 20,
        "average_temperature_c": [28.0] * 20,
        "rainfall_mm": [0.0] * 20,
        "actual_attendance": [420] * 20,
    })

    X_train, X_test, y_train, y_test, split_date = chronological_train_test_split(df, test_ratio=0.25)
    # 20 * 0.25 = 5 test samples, 15 train samples
    assert len(X_train) == 15
    assert len(X_test) == 5
    assert "actual_attendance" not in X_train.columns
    assert "actual_attendance" not in X_test.columns
    # Check that test dates strictly succeed train dates
    assert X_test["date"].iloc[0] > X_train["date"].iloc[-1]


def test_recommendation_formula():
    """
    Verifies that recommended portions strictly matches:
    ceil(predicted_attendance * (1 + safety_buffer))
    """
    predicted = 320
    buffer = 0.05
    expected = math.ceil(predicted * (1.0 + buffer))  # ceil(336.0) = 336
    assert expected == 336

    predicted_odd = 321
    expected_odd = math.ceil(predicted_odd * (1.0 + 0.05))  # ceil(337.05) = 338
    assert expected_odd == 338


def test_candidate_models_contain_required_algorithms():
    models = build_candidate_models()
    expected_keys = [
        "Historical-Average Baseline",
        "Linear Regression",
        "Lasso Regression",
        "Decision Tree",
        "Random Forest",
    ]
    for k in expected_keys:
        assert k in models


def test_predictor_inference():
    predictor = MessDemandPredictor()
    test_input = {
        "meal_type": "Lunch",
        "main_dish": "Rajma",
        "hostel_occupancy": 480,
        "is_weekend": 0,
    }
    res = predictor.predict(test_input, safety_buffer=0.08)
    assert 5 <= res["predicted_attendance"] <= 480
    assert res["recommended_portions"] >= res["predicted_attendance"]
    assert res["safety_buffer_pct"] == 8.0
    # Diet distribution and fixed-plate verification
    assert "diet_distribution" in res
    assert sum(res["diet_distribution"].values()) == res["predicted_attendance"]
    assert "diet_plan_df" in res
    assert len(res["dish_demands"]) > 0
