"""
diet_planner.py
===============
Diet-Based Food Demand Prediction & Fixed-Plate Portion Planning System.

Implements:
1. Configurable Diet Distribution (Normal: 70%, Slim: 15%, Gym/Sports: 15%).
2. Fixed-Plate Portion System with configurable standard serving quantities and units.
3. Portion multipliers (Slim: 0.70, Normal: 1.00, Gym/Sports: 1.50).
4. Dynamic Menu Integration: identifies dishes from authentic JKLU mess menu for
   selected date and meal (Breakfast, Lunch, High Tea, Dinner).
5. Exact student distribution using Largest Remainder Method (Hare-Niemeyer).
6. Total and safety-buffered food quantity calculations across pieces, grams, and ml.
"""

from __future__ import annotations

import os
import json
import math
import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "data", "diet_portion_config.json")

COUNTABLE_UNITS = {"pieces", "piece", "pcs", "pc", "units", "unit"}
BULK_UNITS = {"grams", "g", "kg", "kilograms"}
LIQUID_UNITS = {"ml", "millilitres", "milliliters", "l", "litres", "liters"}
ALL_UNITS = COUNTABLE_UNITS | BULK_UNITS | LIQUID_UNITS

MEAL_ORDER = ["Breakfast", "Lunch", "High Tea", "Dinner"]

# Default system configuration values
DEFAULT_DIET_DISTRIBUTION = {
    "normal_diet_pct": 0.70,
    "slim_diet_pct": 0.15,
    "gym_diet_pct": 0.15,
}

DEFAULT_PORTION_MULTIPLIERS = {
    "slim": 0.70,
    "normal": 1.00,
    "gym": 1.50,
}

DEFAULT_SAFETY_BUFFER = 0.05


def round_half_up(val: float) -> int:
    """
    Standard arithmetic rounding (round half up: 2.1 -> 2, 4.5 -> 5).
    Ensures pieces match expected fixed plate portion requirements.
    """
    return int(math.floor(val + 0.5))


def load_portion_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads portion configuration from JSON file or returns defaults if not found.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data
        except Exception as e:
            print(f"Warning: Failed to load config from {path}: {e}. Using defaults.")

    return {
        "diet_distribution": DEFAULT_DIET_DISTRIBUTION.copy(),
        "portion_multipliers": DEFAULT_PORTION_MULTIPLIERS.copy(),
        "safety_buffer": DEFAULT_SAFETY_BUFFER,
        "dish_portions": {},
    }


def save_portion_config(config: Dict[str, Any], config_path: Optional[str] = None) -> None:
    """
    Saves portion configuration to JSON file.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def update_dish_portion(
    dish_name: str,
    standard_quantity: float,
    unit: str,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Updates or persists the portion configuration for a specific dish.
    """
    cfg = load_portion_config(config_path)
    if "dish_portions" not in cfg:
        cfg["dish_portions"] = {}
    cfg["dish_portions"][dish_name.strip()] = {
        "standard_quantity": standard_quantity,
        "unit": unit,
    }
    save_portion_config(cfg, config_path)
    return cfg["dish_portions"][dish_name.strip()]


def validate_diet_percentages(
    normal_pct: float, slim_pct: float, gym_pct: float
) -> Tuple[bool, str]:
    """
    Validates that diet distribution percentages are non-negative and sum to 1.0 (or 100%).
    Handles both fractional (0.70, 0.15, 0.15) and percentage (70, 15, 15) representations.
    """
    if normal_pct < 0 or slim_pct < 0 or gym_pct < 0:
        return False, "Diet percentages cannot be negative."

    total = normal_pct + slim_pct + gym_pct
    # If passed as 0-100 range
    if total > 2.0:
        if not math.isclose(total, 100.0, abs_tol=0.5):
            return False, f"Diet percentages must sum to 100% (currently {total:.1f}%)."
    else:
        if not math.isclose(total, 1.0, abs_tol=0.005):
            return False, f"Diet proportions must sum to 1.0 / 100% (currently {total * 100:.1f}%)."

    return True, "Valid"


def normalize_percentages(
    normal_pct: float, slim_pct: float, gym_pct: float
) -> Tuple[float, float, float]:
    """Normalizes percentages to fractions summing to 1.0."""
    total = normal_pct + slim_pct + gym_pct
    if total > 2.0:
        return normal_pct / 100.0, slim_pct / 100.0, gym_pct / 100.0
    return normal_pct, slim_pct, gym_pct


def calculate_student_distribution(
    total_attendance: int,
    normal_pct: float = 0.70,
    slim_pct: float = 0.15,
    gym_pct: float = 0.15,
) -> Dict[str, int]:
    """
    Calculates number of students in each diet category using Largest Remainder Method.
    GUARANTEE: The sum of category student counts strictly equals total_attendance.

    Parameters
    ----------
    total_attendance : int
        Predicted student attendance.
    normal_pct, slim_pct, gym_pct : float
        Proportions for Normal, Slim, and Gym/Sports diets.

    Returns
    -------
    Dict[str, int]
        {'Normal': count, 'Slim': count, 'Gym/Sports': count}
    """
    if total_attendance <= 0:
        return {"Normal": 0, "Slim": 0, "Gym/Sports": 0}

    is_valid, msg = validate_diet_percentages(normal_pct, slim_pct, gym_pct)
    if not is_valid:
        raise ValueError(msg)

    n_p, s_p, g_p = normalize_percentages(normal_pct, slim_pct, gym_pct)

    raw_counts = {
        "Normal": total_attendance * n_p,
        "Slim": total_attendance * s_p,
        "Gym/Sports": total_attendance * g_p,
    }

    floored_counts = {k: int(math.floor(v)) for k, v in raw_counts.items()}
    remainders = {k: raw_counts[k] - floored_counts[k] for k in raw_counts}
    unallocated = total_attendance - sum(floored_counts.values())

    # Sort descending by remainder, breaking ties by raw count
    ranked_cats = sorted(remainders.keys(), key=lambda k: (remainders[k], raw_counts[k]), reverse=True)
    for i in range(unallocated):
        cat = ranked_cats[i % len(ranked_cats)]
        floored_counts[cat] += 1

    assert sum(floored_counts.values()) == total_attendance, (
        f"Distribution sum mismatch: {sum(floored_counts.values())} != {total_attendance}"
    )

    return floored_counts


def infer_default_dish_portion(dish_name: str) -> Dict[str, Any]:
    """
    Infers appropriate portion unit and standard quantity for missing or unseen dishes
    using domain heuristics for Indian university mess menus.
    """
    name_clean = dish_name.strip().lower()

    # Pieces / Countable items
    pieces_keywords = [
        "roti", "chapati", "poori", "puri", "paratha", "thepla", "bread", "bhature",
        "samosa", "pakoda", "pakwaan", "vada", "vade", "cutlet", "idli", "dosa",
        "uttapam", "chilla", "tikki", "sandwich", "fruit", "fruits", "egg",
        "gulab jamun", "rasgulla", "papad", "paani puri", "pani puri", "khaman", "dhokla"
    ]
    for kw in pieces_keywords:
        if kw in name_clean:
            if kw in ["roti", "chapati", "thepla", "idli", "dhokla", "khaman", "puri", "poori"]:
                return {"standard_quantity": 3, "unit": "pieces", "inferred": True}
            elif kw in ["paani puri", "pani puri"]:
                return {"standard_quantity": 6, "unit": "pieces", "inferred": True}
            elif kw in ["papad", "fruits", "fruit"]:
                return {"standard_quantity": 1, "unit": "pieces", "inferred": True}
            return {"standard_quantity": 2, "unit": "pieces", "inferred": True}

    # Liquids & Beverages (ml)
    liquids_keywords = [
        "milk", "tea", "coffee", "buttermilk", "curd", "dahi", "raita", "jaljeera",
        "pani", "paani", "rooafza", "rasna", "rasam", "ice cream", "shake", "soup",
        "nimbupani", "nimbupaani", "sambhar"
    ]
    for kw in liquids_keywords:
        if kw in name_clean:
            if kw in ["buttermilk"]:
                return {"standard_quantity": 200, "unit": "ml", "inferred": True}
            elif kw in ["tea", "coffee", "curd", "dahi", "raita", "rasam", "ice cream"]:
                return {"standard_quantity": 100, "unit": "ml", "inferred": True}
            return {"standard_quantity": 150, "unit": "ml", "inferred": True}

    # Dry Vegetables & Fries (grams, smaller portion)
    dry_veg_keywords = [
        "bhindi", "capsicum", "chilli potato", "sevtamatar", "stuffed tomato",
        "malai pyaz", "crispy corn", "corn chat", "cabbage", "cornflakes"
    ]
    for kw in dry_veg_keywords:
        if kw in name_clean:
            return {"standard_quantity": 100, "unit": "grams", "inferred": True}

    # Accompaniments (grams, small)
    if any(kw in name_clean for kw in ["salad", "kachumber"]):
        return {"standard_quantity": 50, "unit": "grams", "inferred": True}
    if any(kw in name_clean for kw in ["chutney", "sauce"]):
        return {"standard_quantity": 30, "unit": "grams", "inferred": True}
    if any(kw in name_clean for kw in ["pickle", "achar", "butter", "jam"]):
        return {"standard_quantity": 15, "unit": "grams", "inferred": True}

    # Rice dishes (grams)
    if "rice" in name_clean or "biryani" in name_clean or "pulao" in name_clean:
        return {"standard_quantity": 150, "unit": "grams", "inferred": True}

    # Default general cooked dish (dal, curry, sabzi, pasta, noodles, poha, halwa, etc.)
    return {"standard_quantity": 150, "unit": "grams", "inferred": True}


def get_standard_portion(dish_name: str, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Retrieves standard fixed-plate portion quantity and unit for a dish,
    with case-insensitive matching and heuristic fallback.
    """
    cfg = config or load_portion_config()
    portions = cfg.get("dish_portions", {})

    dish_strip = dish_name.strip()
    if dish_strip in portions:
        item = portions[dish_strip].copy()
        item["inferred"] = False
        return item

    # Case-insensitive / normalized lookup
    dish_lower = dish_strip.lower()
    for name, p_data in portions.items():
        if name.strip().lower() == dish_lower:
            item = p_data.copy()
            item["inferred"] = False
            return item

    # Fallback heuristic
    return infer_default_dish_portion(dish_strip)


def get_menu_for_date_and_meal(
    date_val: Union[str, datetime.date, datetime.datetime],
    meal_type: str,
) -> Dict[str, Any]:
    """
    Dynamically identifies menu items and primary dish for a given date and meal
    from authentic JKLU mess schedules or deterministic rotation.

    Parameters
    ----------
    date_val : str or datetime.date
        Selected date of service.
    meal_type : str
        One of 'Breakfast', 'Lunch', 'High Tea', 'Dinner'.

    Returns
    -------
    Dict[str, Any]
        {
            'date': 'YYYY-MM-DD',
            'meal_type': str,
            'menu_text': str,
            'main_dish': str,
            'dishes': List[str],
            'menu_source': str,
        }
    """
    from src.synthetic_generator import (
        REAL_WEEKLY_MENUS,
        SYNTHETIC_MENU_ROTATION,
        MEAL_TYPES,
    )

    if isinstance(date_val, (datetime.date, datetime.datetime)):
        iso_date = date_val.strftime("%Y-%m-%d")
        dt = date_val if isinstance(date_val, datetime.date) else date_val.date()
    else:
        iso_date = str(date_val)
        dt = datetime.datetime.strptime(iso_date, "%Y-%m-%d").date()

    if meal_type not in MEAL_TYPES:
        meal_type = "Dinner"

    if iso_date in REAL_WEEKLY_MENUS and meal_type in REAL_WEEKLY_MENUS[iso_date]:
        menu_text, main_dish = REAL_WEEKLY_MENUS[iso_date][meal_type]
        menu_source = "official_signed_menu"
    else:
        day_idx = dt.timetuple().tm_yday
        rot_idx = (day_idx * 3 + MEAL_TYPES.index(meal_type)) % len(SYNTHETIC_MENU_ROTATION[meal_type])
        menu_text, main_dish = SYNTHETIC_MENU_ROTATION[meal_type][rot_idx]
        menu_source = "synthetic_rotation"

    # Split menu items dynamically
    dishes = [d.strip() for d in menu_text.split(",") if d.strip()]

    return {
        "date": iso_date,
        "meal_type": meal_type,
        "menu_text": menu_text,
        "main_dish": main_dish,
        "dishes": dishes,
        "menu_source": menu_source,
    }


def calculate_dish_portions(
    dish_name: str,
    student_distribution: Dict[str, int],
    standard_quantity: Optional[float] = None,
    unit: Optional[str] = None,
    multipliers: Optional[Dict[str, float]] = None,
    safety_buffer: float = 0.05,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calculates portion quantities and total demand for a specific dish.

    Formula:
      Total Quantity = (Slim Students * Slim Portion)
                     + (Normal Students * Normal Portion)
                     + (Gym/Sports Students * Gym/Sports Portion)

      Final Quantity = Total Quantity * (1 + Safety Buffer)
    """
    mults = multipliers or DEFAULT_PORTION_MULTIPLIERS
    slim_mult = mults.get("slim", 0.70)
    normal_mult = mults.get("normal", 1.00)
    gym_mult = mults.get("gym", 1.50)

    # Check if specific dish has overrides in config
    if config and "dish_portions" in config:
        portions_map = config["dish_portions"]
        dish_entry = portions_map.get(dish_name) or portions_map.get(dish_name.strip())
        if dish_entry:
            if standard_quantity is None and "standard_quantity" in dish_entry:
                standard_quantity = float(dish_entry["standard_quantity"])
            if unit is None and "unit" in dish_entry:
                unit = str(dish_entry["unit"])
            if "slim_mult" in dish_entry:
                slim_mult = float(dish_entry["slim_mult"])
            if "normal_mult" in dish_entry:
                normal_mult = float(dish_entry["normal_mult"])
            if "gym_mult" in dish_entry:
                gym_mult = float(dish_entry["gym_mult"])

    # Resolve standard portion and unit
    if standard_quantity is None or unit is None:
        p_info = get_standard_portion(dish_name, config)
        std_qty = standard_quantity if standard_quantity is not None else p_info["standard_quantity"]
        dish_unit = unit if unit is not None else p_info["unit"]
    else:
        std_qty = standard_quantity
        dish_unit = unit

    is_countable = dish_unit.lower() in COUNTABLE_UNITS

    # Calculate per-diet portions
    if is_countable:
        # Round half up to whole pieces (e.g. 3 * 0.7 = 2.1 -> 2; 3 * 1.5 = 4.5 -> 5)
        slim_portion = max(1, round_half_up(std_qty * slim_mult)) if std_qty >= 1 else std_qty * slim_mult
        normal_portion = max(1, round_half_up(std_qty * normal_mult)) if std_qty >= 1 else std_qty * normal_mult
        gym_portion = max(1, round_half_up(std_qty * gym_mult)) if std_qty >= 1 else std_qty * gym_mult
    else:
        slim_portion = round(std_qty * slim_mult, 1)
        normal_portion = round(std_qty * normal_mult, 1)
        gym_portion = round(std_qty * gym_mult, 1)

    normal_students = student_distribution.get("Normal", 0)
    slim_students = student_distribution.get("Slim", 0)
    gym_students = student_distribution.get("Gym/Sports", 0)

    slim_total = slim_students * slim_portion
    normal_total = normal_students * normal_portion
    gym_total = gym_students * gym_portion

    total_quantity = slim_total + normal_total + gym_total
    safety_buffer = max(0.0, float(safety_buffer))
    raw_final = total_quantity * (1.0 + safety_buffer)

    if is_countable:
        # Avoid IEEE-754 floating point precision artifacts (e.g. 100 * 1.1 = 110.00000000000001)
        final_quantity = int(math.ceil(round(raw_final, 6)))
        buffer_quantity = final_quantity - total_quantity
    else:
        final_quantity = round(raw_final, 1)
        buffer_quantity = round(final_quantity - total_quantity, 1)

    # Formatted display string
    if is_countable:
        formatted_final = f"{final_quantity:,} {dish_unit}"
    elif dish_unit.lower() in {"grams", "g"}:
        if final_quantity >= 1000:
            formatted_final = f"{final_quantity / 1000.0:.2f} kg ({final_quantity:,.0f} g)"
        else:
            formatted_final = f"{final_quantity:,.0f} g"
    elif dish_unit.lower() in {"ml", "millilitres", "milliliters"}:
        if final_quantity >= 1000:
            formatted_final = f"{final_quantity / 1000.0:.2f} L ({final_quantity:,.0f} ml)"
        else:
            formatted_final = f"{final_quantity:,.0f} ml"
    else:
        formatted_final = f"{final_quantity:,} {dish_unit}"

    return {
        "dish_name": dish_name,
        "unit": dish_unit,
        "standard_quantity": std_qty,
        "slim_portion": slim_portion,
        "normal_portion": normal_portion,
        "gym_portion": gym_portion,
        "slim_students": slim_students,
        "normal_students": normal_students,
        "gym_students": gym_students,
        "slim_total": slim_total,
        "normal_total": normal_total,
        "gym_total": gym_total,
        "total_quantity": total_quantity,
        "safety_buffer_pct": round(safety_buffer * 100, 1),
        "buffer_quantity": buffer_quantity,
        "final_quantity": final_quantity,
        "formatted_final": formatted_final,
    }


class DietDemandPlan:
    """
    Encapsulates complete diet-based food preparation demand plan for a meal service.
    """

    def __init__(
        self,
        predicted_attendance: int,
        date: str,
        meal_type: str,
        student_distribution: Dict[str, int],
        diet_percentages: Dict[str, float],
        portion_multipliers: Dict[str, float],
        safety_buffer: float,
        dish_demands: List[Dict[str, Any]],
        menu_text: str = "",
        main_dish: str = "",
        menu_source: str = "",
    ):
        self.predicted_attendance = predicted_attendance
        self.date = date
        self.meal_type = meal_type
        self.student_distribution = student_distribution
        self.diet_percentages = diet_percentages
        self.portion_multipliers = portion_multipliers
        self.safety_buffer = safety_buffer
        self.dish_demands = dish_demands
        self.menu_text = menu_text
        self.main_dish = main_dish
        self.menu_source = menu_source

    def to_dict(self) -> Dict[str, Any]:
        """Converts plan to serializable dictionary."""
        return {
            "predicted_attendance": self.predicted_attendance,
            "date": self.date,
            "meal_type": self.meal_type,
            "main_dish": self.main_dish,
            "menu_text": self.menu_text,
            "menu_source": self.menu_source,
            "safety_buffer_pct": round(self.safety_buffer * 100, 1),
            "student_distribution": self.student_distribution,
            "diet_percentages": self.diet_percentages,
            "portion_multipliers": self.portion_multipliers,
            "dish_demands": self.dish_demands,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """
        Converts dish demands to a clear DataFrame suitable for display and CSV export.
        """
        records = []
        for d in self.dish_demands:
            records.append({
                "Dish": d["dish_name"],
                "Unit": d["unit"],
                "Standard Serving (100%)": d["standard_quantity"],
                "Slim Portion (70%)": d["slim_portion"],
                "Gym Portion (150%)": d["gym_portion"],
                "Slim Demand": d["slim_total"],
                "Normal Demand": d["normal_total"],
                "Gym Demand": d["gym_total"],
                "Base Total Required": d["total_quantity"],
                f"Safety Buffer (+{d['safety_buffer_pct']}%)": d["buffer_quantity"],
                "Final Preparation Target": d["final_quantity"],
                "Target Display": d["formatted_final"],
            })
        return pd.DataFrame(records)


def generate_diet_demand_plan(
    predicted_attendance: int,
    date: Union[str, datetime.date],
    meal_type: str,
    dishes: Optional[List[str]] = None,
    normal_pct: float = 0.70,
    slim_pct: float = 0.15,
    gym_pct: float = 0.15,
    slim_mult: float = 0.70,
    normal_mult: float = 1.00,
    gym_mult: float = 1.50,
    safety_buffer: float = 0.05,
    config: Optional[Dict[str, Any]] = None,
) -> DietDemandPlan:
    """
    End-to-end generator for diet-based food preparation planning.

    Parameters
    ----------
    predicted_attendance : int
        Predicted number of students from ML model.
    date : str or datetime.date
        Meal date.
    meal_type : str
        'Breakfast', 'Lunch', 'High Tea', 'Dinner'.
    dishes : Optional[List[str]]
        Explicit dishes to calculate. If None, dynamically resolved from JKLU menu.
    normal_pct, slim_pct, gym_pct : float
        Diet category percentages.
    slim_mult, normal_mult, gym_mult : float
        Diet portion multipliers.
    safety_buffer : float
        Fractional safety buffer (e.g. 0.05 for 5%).
    config : Optional[Dict[str, Any]]
        Loaded portion configuration dictionary.
    """
    # 1. Distribute students
    students = calculate_student_distribution(
        predicted_attendance, normal_pct=normal_pct, slim_pct=slim_pct, gym_pct=gym_pct
    )

    # 2. Resolve menu dishes dynamically
    menu_info = get_menu_for_date_and_meal(date, meal_type)
    active_dishes = dishes if (dishes is not None and len(dishes) > 0) else menu_info["dishes"]

    multipliers = {
        "slim": slim_mult,
        "normal": normal_mult,
        "gym": gym_mult,
    }

    # 3. Calculate portions for each active dish
    dish_demands = []
    for dish in active_dishes:
        d_res = calculate_dish_portions(
            dish_name=dish,
            student_distribution=students,
            multipliers=multipliers,
            safety_buffer=safety_buffer,
            config=config,
        )
        dish_demands.append(d_res)

    norm_n, norm_s, norm_g = normalize_percentages(normal_pct, slim_pct, gym_pct)

    return DietDemandPlan(
        predicted_attendance=predicted_attendance,
        date=menu_info["date"],
        meal_type=meal_type,
        student_distribution=students,
        diet_percentages={
            "Normal": round(norm_n * 100, 1),
            "Slim": round(norm_s * 100, 1),
            "Gym/Sports": round(norm_g * 100, 1),
        },
        portion_multipliers=multipliers,
        safety_buffer=safety_buffer,
        dish_demands=dish_demands,
        menu_text=menu_info["menu_text"],
        main_dish=menu_info["main_dish"],
        menu_source=menu_info["menu_source"],
    )
