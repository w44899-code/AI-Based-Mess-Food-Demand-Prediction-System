"""
test_diet_planner.py
====================
Comprehensive test suite verifying:
1. Default distribution (70% Normal, 15% Slim, 15% Gym/Sports).
2. Correct student count calculation (exact sum guarantee).
3. Portion multipliers (0.70 Slim, 1.00 Normal, 1.50 Gym/Sports).
4. Dish-wise food quantity calculations (pieces, grams, ml).
5. Safety buffer calculations.
6. Dynamic menu-dependent dish selection (e.g. 2026-10-05 Monday Lunch).
7. Fallback handling for missing portion configurations.
8. Detection and rejection of invalid diet percentages.
9. Compatibility with the existing attendance prediction model.
10. End-to-end plan generation and DataFrame export.
"""

import math
import pytest
import pandas as pd
import numpy as np

from src.diet_planner import (
    DEFAULT_DIET_DISTRIBUTION,
    DEFAULT_PORTION_MULTIPLIERS,
    DEFAULT_SAFETY_BUFFER,
    calculate_student_distribution,
    calculate_dish_portions,
    get_standard_portion,
    infer_default_dish_portion,
    get_menu_for_date_and_meal,
    generate_diet_demand_plan,
    validate_diet_percentages,
    round_half_up,
)
from src.predict import MessDemandPredictor, predict_demand


# 1. Default distribution
def test_default_distribution_values():
    assert DEFAULT_DIET_DISTRIBUTION["normal_diet_pct"] == 0.70
    assert DEFAULT_DIET_DISTRIBUTION["slim_diet_pct"] == 0.15
    assert DEFAULT_DIET_DISTRIBUTION["gym_diet_pct"] == 0.15
    assert math.isclose(sum(DEFAULT_DIET_DISTRIBUTION.values()), 1.0)


# 2. Correct student count calculation (exact sum guarantee)
def test_student_distribution_exact_sum():
    # Example from prompt: 400 students -> 280 Normal, 60 Slim, 60 Gym
    dist_400 = calculate_student_distribution(400, 0.70, 0.15, 0.15)
    assert dist_400 == {"Normal": 280, "Slim": 60, "Gym/Sports": 60}
    assert sum(dist_400.values()) == 400

    # Test edge case with uneven division (401 students)
    dist_401 = calculate_student_distribution(401, 0.70, 0.15, 0.15)
    assert sum(dist_401.values()) == 401
    assert dist_401["Normal"] == 281
    assert dist_401["Slim"] == 60
    assert dist_401["Gym/Sports"] == 60

    # Test across random attendance ranges
    for att in [5, 47, 103, 250, 489, 515, 600]:
        d = calculate_student_distribution(att, 0.70, 0.15, 0.15)
        assert sum(d.values()) == att
        assert all(v >= 0 for v in d.values())

    # Zero attendance
    d_zero = calculate_student_distribution(0, 0.70, 0.15, 0.15)
    assert sum(d_zero.values()) == 0


# 3. Portion multipliers
def test_portion_multipliers():
    assert DEFAULT_PORTION_MULTIPLIERS["slim"] == 0.70
    assert DEFAULT_PORTION_MULTIPLIERS["normal"] == 1.00
    assert DEFAULT_PORTION_MULTIPLIERS["gym"] == 1.50

    # Chapati serving = 3 pieces
    # Slim: 3 * 0.70 = 2.1 -> 2 pieces
    # Normal: 3 * 1.00 = 3 pieces
    # Gym/Sports: 3 * 1.50 = 4.5 -> 5 pieces
    assert round_half_up(3 * 0.70) == 2
    assert round_half_up(3 * 1.00) == 3
    assert round_half_up(3 * 1.50) == 5


# 4. Dish-wise food quantity calculations (Pieces example from prompt)
def test_dish_wise_quantity_pieces_chapati():
    student_dist = {"Normal": 280, "Slim": 60, "Gym/Sports": 60}
    res = calculate_dish_portions(
        dish_name="Chapati",
        student_distribution=student_dist,
        standard_quantity=3,
        unit="pieces",
        safety_buffer=0.05,
    )
    # Calculation:
    # Normal = 280 * 3 = 840
    # Slim = 60 * 2 = 120
    # Gym/Sports = 60 * 5 = 300
    # Total = 1,260 chapatis
    # With 5% safety buffer = 1,323 chapatis
    assert res["slim_portion"] == 2
    assert res["normal_portion"] == 3
    assert res["gym_portion"] == 5
    assert res["slim_total"] == 120
    assert res["normal_total"] == 840
    assert res["gym_total"] == 300
    assert res["total_quantity"] == 1260
    assert res["final_quantity"] == 1323
    assert "1,323 pieces" in res["formatted_final"]


# 4b. Dish-wise food quantity calculations (Bulk grams & Liquid ml)
def test_dish_wise_quantity_grams_and_ml():
    student_dist = {"Normal": 280, "Slim": 60, "Gym/Sports": 60}

    # Dal: 150 grams standard
    # Slim: 150 * 0.7 = 105g; Normal: 150g; Gym: 225g
    # Slim demand: 60 * 105 = 6300g
    # Normal demand: 280 * 150 = 42000g
    # Gym demand: 60 * 225 = 13500g
    # Total = 61800g
    # +5% buffer = 61800 * 1.05 = 64890g (64.89 kg)
    res_dal = calculate_dish_portions(
        dish_name="Rajma",
        student_distribution=student_dist,
        standard_quantity=150,
        unit="grams",
        safety_buffer=0.05,
    )
    assert res_dal["slim_portion"] == 105.0
    assert res_dal["normal_portion"] == 150.0
    assert res_dal["gym_portion"] == 225.0
    assert res_dal["total_quantity"] == 61800.0
    assert res_dal["final_quantity"] == 64890.0
    assert "64.89 kg" in res_dal["formatted_final"]

    # Buttermilk: 200 ml standard
    # Slim: 200 * 0.7 = 140ml; Normal: 200ml; Gym: 300ml
    # Slim demand: 60 * 140 = 8400ml
    # Normal demand: 280 * 200 = 56000ml
    # Gym demand: 60 * 300 = 18000ml
    # Total = 82400ml
    # +5% buffer = 82400 * 1.05 = 86520ml (86.52 L)
    res_bm = calculate_dish_portions(
        dish_name="Buttermilk",
        student_distribution=student_dist,
        standard_quantity=200,
        unit="ml",
        safety_buffer=0.05,
    )
    assert res_bm["total_quantity"] == 82400.0
    assert res_bm["final_quantity"] == 86520.0
    assert "86.52 L" in res_bm["formatted_final"]


# 5. Safety buffer calculations
def test_safety_buffer_variations():
    student_dist = {"Normal": 100, "Slim": 0, "Gym/Sports": 0}
    # 100 chapatis base
    # Buffer 0%: 100
    res_0 = calculate_dish_portions("Roti", student_dist, standard_quantity=1, unit="pieces", safety_buffer=0.0)
    assert res_0["final_quantity"] == 100

    # Buffer 10%: 110
    res_10 = calculate_dish_portions("Roti", student_dist, standard_quantity=1, unit="pieces", safety_buffer=0.10)
    assert res_10["final_quantity"] == 110


# 6. Menu-dependent dish selection (Official JKLU Menu test)
def test_menu_dependent_dish_selection_monday_lunch():
    # 2026-10-05 (Monday) Lunch
    menu_info = get_menu_for_date_and_meal("2026-10-05", "Lunch")
    assert menu_info["menu_source"] == "official_signed_menu"
    expected_dishes = ["Kurkure Bhindi", "Dal Rice", "Buttermilk", "Lobia Masala", "Roti"]
    for dish in expected_dishes:
        assert dish in menu_info["dishes"]

    # Plan only calculates portions for actual dishes present in that meal
    plan = generate_diet_demand_plan(
        predicted_attendance=400,
        date="2026-10-05",
        meal_type="Lunch",
    )
    calculated_dishes = [d["dish_name"] for d in plan.dish_demands]
    assert calculated_dishes == expected_dishes


# 7. Missing portion configurations fallback
def test_missing_portion_configuration_fallback():
    # Test completely novel / unconfigured dish names
    p_unknown_roti = get_standard_portion("Grandma Masala Roti")
    assert p_unknown_roti["unit"] == "pieces"
    assert p_unknown_roti["standard_quantity"] in [2, 3]
    assert p_unknown_roti["inferred"] is True

    p_unknown_shake = get_standard_portion("Mango Shake")
    assert p_unknown_shake["unit"] == "ml"
    assert p_unknown_shake["standard_quantity"] == 150
    assert p_unknown_shake["inferred"] is True

    p_unknown_curry = get_standard_portion("Exotic Tofu Curry")
    assert p_unknown_curry["unit"] == "grams"
    assert p_unknown_curry["standard_quantity"] == 150
    assert p_unknown_curry["inferred"] is True


# 8. Detection and rejection of invalid diet percentages
def test_invalid_diet_percentages():
    # Sum != 100%
    is_valid, msg = validate_diet_percentages(0.50, 0.20, 0.20)  # sums to 0.90
    assert not is_valid
    assert "must sum to" in msg

    # Negative percentage
    is_valid, msg = validate_diet_percentages(-0.10, 0.60, 0.50)
    assert not is_valid
    assert "cannot be negative" in msg

    # Raises ValueError when passed to calculation
    with pytest.raises(ValueError, match="must sum to"):
        calculate_student_distribution(400, normal_pct=0.60, slim_pct=0.20, gym_pct=0.10)


# 9. Compatibility with the existing prediction model
def test_predict_demand_compatibility():
    predictor = MessDemandPredictor()
    test_input = {
        "date": "2026-10-05",
        "meal_type": "Lunch",
        "main_dish": "Kurkure Bhindi",
        "hostel_occupancy": 500,
        "is_weekend": 0,
    }
    result = predictor.predict(test_input, safety_buffer=0.05)

    # Core attendance model keys preserved
    assert "predicted_attendance" in result
    assert "recommended_portions" in result
    assert "safety_buffer_pct" in result
    assert result["safety_buffer_pct"] == 5.0
    assert 5 <= result["predicted_attendance"] <= 500

    # Diet attributes attached seamlessly
    assert "diet_distribution" in result
    assert "diet_percentages" in result
    assert "dish_demands" in result
    assert "diet_plan_df" in result

    # Student counts must sum to attendance
    diet_dist = result["diet_distribution"]
    assert sum(diet_dist.values()) == result["predicted_attendance"]

    # Check that df has actual menu dishes
    df = result["diet_plan_df"]
    assert len(df) == 5
    assert set(df["Dish"].values) == {"Kurkure Bhindi", "Dal Rice", "Buttermilk", "Lobia Masala", "Roti"}


# 10. DataFrame export format
def test_diet_plan_dataframe_export():
    plan = generate_diet_demand_plan(
        predicted_attendance=350,
        date="2026-10-05",
        meal_type="Lunch",
    )
    df = plan.to_dataframe()
    expected_columns = [
        "Dish",
        "Unit",
        "Standard Serving (100%)",
        "Slim Portion (70%)",
        "Gym Portion (150%)",
        "Slim Demand",
        "Normal Demand",
        "Gym Demand",
        "Base Total Required",
        "Safety Buffer (+5.0%)",
        "Final Preparation Target",
        "Target Display",
    ]
    for col in expected_columns:
        assert col in df.columns
    assert len(df) > 0
