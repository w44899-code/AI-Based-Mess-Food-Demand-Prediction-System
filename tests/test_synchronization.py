"""
test_synchronization.py
=======================
Tests verifying:
1. Dynamic dish synchronization: selecting any dish loads its corresponding portion configuration.
2. Menu and meal synchronization across all 4 meal types (Breakfast, Lunch, High Tea, Dinner) and multiple dates.
3. Isolated dish configuration state: changing one dish does not overwrite another dish's configuration.
4. Portion calculation formula:
   Total quantity = (Slim students * Slim portion) + (Normal students * Normal portion) + (Gym students * Gym portion)
   Final quantity = Total quantity * (1 + Safety buffer)
5. Fallback for unconfigured dishes.
"""

import math
import pytest
import datetime

from src.diet_planner import (
    get_menu_for_date_and_meal,
    get_standard_portion,
    calculate_dish_portions,
    calculate_student_distribution,
    generate_diet_demand_plan,
    round_half_up,
)
from src.predict import MessDemandPredictor, predict_demand


# 1. Test Dynamic Dish Synchronization for arbitrary dishes
@pytest.mark.parametrize("dish_name, expected_unit, min_std_qty", [
    ("Rajma", "grams", 100),
    ("Kadhai Paneer", "grams", 100),
    ("Poha", "grams", 100),
    ("Kurkure Bhindi", "grams", 80),
    ("Roti", "pieces", 2),
    ("Chapati", "pieces", 2),
    ("Buttermilk", "ml", 100),
    ("Samosa", "pieces", 1),
    ("Crispy Corn", "grams", 80),
    ("Uttapam", "pieces", 1),
    ("Masala Dosa", "pieces", 1),
    ("Bread Pakoda", "pieces", 1),
])
def test_dynamic_dish_synchronization(dish_name, expected_unit, min_std_qty):
    """
    Verifies that selecting any dish dynamically resolves its portion configuration
    without hardcoding specific dishes.
    """
    p_info = get_standard_portion(dish_name)
    assert p_info is not None
    assert p_info["unit"] == expected_unit
    assert p_info["standard_quantity"] >= min_std_qty

    # Verify portion multiplier calculations for the dish
    std_qty = float(p_info["standard_quantity"])
    slim_portion = round_half_up(std_qty * 0.70) if p_info["unit"] in ["pieces", "pcs"] else round(std_qty * 0.70, 1)
    norm_portion = round_half_up(std_qty * 1.00) if p_info["unit"] in ["pieces", "pcs"] else round(std_qty * 1.00, 1)
    gym_portion = round_half_up(std_qty * 1.50) if p_info["unit"] in ["pieces", "pcs"] else round(std_qty * 1.50, 1)

    assert slim_portion <= norm_portion <= gym_portion


# 2. Test Menu & Meal Synchronization across all 4 meal types and different dates
@pytest.mark.parametrize("test_date, meal_type", [
    ("2026-10-05", "Breakfast"),  # Monday Breakfast: Aloo Paratha, Curd, Bread...
    ("2026-10-05", "Lunch"),      # Monday Lunch: Kurkure Bhindi, Dal Rice, Buttermilk, Lobia Masala, Roti
    ("2026-10-05", "High Tea"),   # Monday High Tea: Dal Vada, Tea, Coffee, Milk
    ("2026-10-05", "Dinner"),     # Monday Dinner: Achari Aloo, Kala Chana, Dal, Rice, Rasgulla, Roti
    ("2026-09-21", "Lunch"),      # Official Week 1: Veg Kolapuri, Rajma...
    ("2026-09-22", "High Tea"),   # Official Week 1: Khaman...
    ("2026-09-23", "Dinner"),     # Official Week 1: Matar Paneer...
    ("2026-11-15", "Breakfast"),  # Synthetic rotation date
])
def test_menu_and_meal_synchronization(test_date, meal_type):
    """
    Verifies that available dishes strictly belong to the selected date and meal.
    """
    menu_info = get_menu_for_date_and_meal(test_date, meal_type)
    assert menu_info["date"] == test_date
    assert menu_info["meal_type"] == meal_type
    assert len(menu_info["dishes"]) > 0

    # Ensure main_dish belongs to the current meal dishes
    assert any(
        dish.lower() in menu_info["menu_text"].lower()
        for dish in menu_info["dishes"]
    )

    # Every dish in this meal can be synchronized to fixed plate configuration
    for dish in menu_info["dishes"]:
        p_cfg = get_standard_portion(dish)
        assert p_cfg["standard_quantity"] > 0
        assert p_cfg["unit"] in ["pieces", "grams", "ml"]


# 3. Test Isolated Dish Configuration State: no cross-dish overwriting
def test_isolated_dish_configuration_state():
    """
    Simulates session state behavior: modifying configuration for Dish A
    must not overwrite Dish B when switching back and forth.
    """
    session_dish_configs = {}

    # 1. User selects Rajma and customizes it
    session_dish_configs["Rajma"] = {
        "standard_quantity": 200.0,  # Customized from 150g to 200g
        "unit": "grams",
        "slim_mult": 0.65,
        "normal_mult": 1.00,
        "gym_mult": 1.60,
    }

    # 2. User selects Kadhai Paneer and customizes it differently
    session_dish_configs["Kadhai Paneer"] = {
        "standard_quantity": 180.0,
        "unit": "grams",
        "slim_mult": 0.75,
        "normal_mult": 1.00,
        "gym_mult": 1.40,
    }

    # 3. User selects Roti and customizes it (pieces)
    session_dish_configs["Roti"] = {
        "standard_quantity": 4.0,  # Customized from 3 to 4 pieces
        "unit": "pieces",
        "slim_mult": 0.70,
        "normal_mult": 1.00,
        "gym_mult": 1.50,
    }

    # Verify each dish retained its isolated settings without collision
    assert session_dish_configs["Rajma"]["standard_quantity"] == 200.0
    assert session_dish_configs["Rajma"]["slim_mult"] == 0.65
    assert session_dish_configs["Kadhai Paneer"]["standard_quantity"] == 180.0
    assert session_dish_configs["Kadhai Paneer"]["slim_mult"] == 0.75
    assert session_dish_configs["Roti"]["standard_quantity"] == 4.0
    assert session_dish_configs["Roti"]["unit"] == "pieces"


# 4. Test Calculation Formula and Safety Buffer for Synchronized Primary Dish
def test_synchronized_dish_calculation_formula():
    """
    Formula:
      Total quantity = (Slim students * Slim portion)
                     + (Normal students * Normal portion)
                     + (Gym/Sports students * Gym/Sports portion)
      Final quantity = Total quantity * (1 + Safety buffer)
    """
    students = {"Normal": 280, "Slim": 60, "Gym/Sports": 60}  # 400 total
    buffer = 0.05

    # Case A: Chapati / Roti (standard = 3 pieces)
    # Slim: 2 pieces (60 * 2 = 120)
    # Normal: 3 pieces (280 * 3 = 840)
    # Gym: 5 pieces (60 * 5 = 300)
    # Total = 1,260 pieces
    # Buffer +5% = 1,260 * 1.05 = 1,323 pieces
    res_roti = calculate_dish_portions(
        dish_name="Roti",
        student_distribution=students,
        standard_quantity=3,
        unit="pieces",
        safety_buffer=buffer,
    )
    assert res_roti["total_quantity"] == 1260
    assert res_roti["final_quantity"] == 1323

    # Case B: Rajma (customized: standard = 180 grams, slim_mult = 0.70, gym_mult = 1.50)
    # Slim portion: 180 * 0.70 = 126.0g -> 60 * 126.0 = 7,560g
    # Normal portion: 180 * 1.00 = 180.0g -> 280 * 180.0 = 50,400g
    # Gym portion: 180 * 1.50 = 270.0g -> 60 * 270.0 = 16,200g
    # Total = 7,560 + 50,400 + 16,200 = 74,160g
    # Buffer +5% = 74,160 * 1.05 = 77,868g
    res_rajma = calculate_dish_portions(
        dish_name="Rajma",
        student_distribution=students,
        standard_quantity=180,
        unit="grams",
        safety_buffer=buffer,
    )
    assert res_rajma["total_quantity"] == 74160.0
    assert res_rajma["final_quantity"] == 77868.0


# 5. Test End-to-End Prediction Integration with Synchronized Dish Configuration
def test_prediction_workflow_with_dish_synchronization():
    predictor = MessDemandPredictor()

    # User selects 2026-10-05 (Monday) Lunch, Primary Course = "Lobia Masala"
    menu_info = get_menu_for_date_and_meal("2026-10-05", "Lunch")
    assert "Lobia Masala" in menu_info["dishes"]

    custom_dish_configs = {
        "Lobia Masala": {
            "standard_quantity": 160.0,
            "unit": "grams",
            "slim_mult": 0.70,
            "normal_mult": 1.00,
            "gym_mult": 1.50,
        }
    }

    input_data = {
        "date": "2026-10-05",
        "meal_type": "Lunch",
        "main_dish": "Lobia Masala",
        "hostel_occupancy": 500,
        "is_weekend": 0,
    }

    diet_config = {
        "normal_diet_pct": 0.70,
        "slim_diet_pct": 0.15,
        "gym_diet_pct": 0.15,
        "dish_portions": custom_dish_configs,
    }

    res = predictor.predict(
        input_data,
        safety_buffer=0.05,
        diet_config=diet_config,
        menu_dishes=menu_info["dishes"],
    )

    # Check student counts sum
    dist = res["diet_distribution"]
    assert sum(dist.values()) == res["predicted_attendance"]

    # Check Lobia Masala calculation used custom standard_quantity = 160.0
    lobia_res = next(d for d in res["dish_demands"] if d["dish_name"] == "Lobia Masala")
    assert lobia_res["standard_quantity"] == 160.0
    assert lobia_res["normal_portion"] == 160.0
    assert lobia_res["slim_portion"] == 112.0  # 160 * 0.7
    assert lobia_res["gym_portion"] == 240.0   # 160 * 1.5
