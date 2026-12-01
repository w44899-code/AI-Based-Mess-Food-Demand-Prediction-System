"""
predict.py
==========
Inference module for mess food demand prediction and food preparation recommendation.

Workflow:
1. User selects date and meal.
2. Existing ML model predicts total student attendance.
3. System applies the diet distribution (70% Normal, 15% Slim, 15% Gym/Sports).
4. Calculates the number of students in each category (summing exactly to predicted attendance).
5. Retrieves the standard fixed-plate quantities for the actual menu dishes.
6. Calculates the quantity required for each diet category.
7. Calculates total food demand for every dish.
8. Applies the safety buffer.
9. Produces the final food preparation recommendation.
"""

from __future__ import annotations

import os
import math
import argparse
from typing import Dict, Any, Optional, List
import joblib
import pandas as pd
import numpy as np

from src.synthetic_generator import PROVISIONAL_PREFERENCE_WEIGHTS
from src.diet_planner import (
    generate_diet_demand_plan,
    DEFAULT_DIET_DISTRIBUTION,
    DEFAULT_PORTION_MULTIPLIERS,
    DEFAULT_SAFETY_BUFFER,
)


class MessDemandPredictor:
    """
    Predictor class wrapping the saved machine learning pipeline and
    operational diet-based fixed-plate portion planning system.
    """

    def __init__(self, model_path: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = model_path or os.path.join(base_dir, "models", "best_model.joblib")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Trained model pipeline not found at {self.model_path}. "
                "Please run 'python -m src.train' first."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(
        self,
        features: Dict[str, Any],
        safety_buffer: float = 0.05,
        diet_config: Optional[Dict[str, Any]] = None,
        menu_dishes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generates attendance prediction and transparent preparation portion recommendation.

        Parameters
        ----------
        features : Dict[str, Any]
            Dictionary containing meal context (meal_type, main_dish, hostel_occupancy, etc.)
        safety_buffer : float
            Fractional buffer (e.g. 0.05 for 5%) to guard against stockouts.
        diet_config : Optional[Dict[str, Any]]
            Configurable diet distribution percentages and portion multipliers.
        menu_dishes : Optional[List[str]]
            Specific dishes for the meal. If None, dynamically resolved from JKLU menu.

        Returns
        -------
        Dict[str, Any]
            Structured prediction results, diet distribution, and dish preparation recommendations.
        """
        # Ensure default values for missing contextual parameters
        input_dict = {
            "date": str(features.get("date", "2026-10-18")),
            "day_of_week": features.get("day_of_week", "Monday"),
            "meal_type": features.get("meal_type", "Lunch"),
            "main_dish": features.get("main_dish", "Rajma"),
            "meal_preference_score": float(
                features.get(
                    "meal_preference_score",
                    PROVISIONAL_PREFERENCE_WEIGHTS.get(features.get("main_dish", ""), 3.75),
                )
            ),
            "hostel_occupancy": int(features.get("hostel_occupancy", 500)),
            "is_weekend": int(features.get("is_weekend", 0)),
            "is_holiday": int(features.get("is_holiday", 0)),
            "is_exam_period": int(features.get("is_exam_period", 0)),
            "is_campus_event": int(features.get("is_campus_event", 0)),
            "campus_event_type": features.get("campus_event_type", "None"),
            "class_activity_level": features.get("class_activity_level", "Normal"),
            "average_temperature_c": float(features.get("average_temperature_c", 28.0)),
            "rainfall_mm": float(features.get("rainfall_mm", 0.0)),
            "month": int(features.get("month", 10)),
        }

        occupancy = input_dict["hostel_occupancy"]

        # Default plausible historical lag heuristics if not explicitly passed
        meal_ratios = {"Breakfast": 0.68, "Lunch": 0.86, "High Tea": 0.58, "Dinner": 0.88}
        default_ratio = meal_ratios.get(input_dict["meal_type"], 0.75)

        input_dict["previous_same_meal_attendance"] = float(
            features.get("previous_same_meal_attendance", round(occupancy * default_ratio, 1))
        )
        input_dict["same_meal_last_week_attendance"] = float(
            features.get("same_meal_last_week_attendance", round(occupancy * default_ratio, 1))
        )
        input_dict["rolling_7_day_attendance"] = float(
            features.get("rolling_7_day_attendance", round(occupancy * default_ratio, 1))
        )

        input_df = pd.DataFrame([input_dict])

        # Model inference: Total student attendance
        raw_pred = self.pipeline.predict(input_df)[0]
        # Physical boundary clipping: between 5 students and hostel occupancy
        predicted_attendance = int(round(np.clip(raw_pred, 5, occupancy)))

        # Operational decision-support formula:
        safety_buffer = max(0.0, float(safety_buffer))
        recommended_portions = math.ceil(predicted_attendance * (1.0 + safety_buffer))
        buffer_portions = recommended_portions - predicted_attendance

        # Diet Distribution & Fixed-Plate Integration
        cfg = diet_config or {}
        normal_pct = float(cfg.get("normal_diet_pct", features.get("normal_diet_pct", DEFAULT_DIET_DISTRIBUTION["normal_diet_pct"])))
        slim_pct = float(cfg.get("slim_diet_pct", features.get("slim_diet_pct", DEFAULT_DIET_DISTRIBUTION["slim_diet_pct"])))
        gym_pct = float(cfg.get("gym_diet_pct", features.get("gym_diet_pct", DEFAULT_DIET_DISTRIBUTION["gym_diet_pct"])))

        mults = cfg.get("portion_multipliers", {})
        slim_mult = float(mults.get("slim", features.get("slim_portion_multiplier", DEFAULT_PORTION_MULTIPLIERS["slim"])))
        normal_mult = float(mults.get("normal", features.get("normal_portion_multiplier", DEFAULT_PORTION_MULTIPLIERS["normal"])))
        gym_mult = float(mults.get("gym", features.get("gym_portion_multiplier", DEFAULT_PORTION_MULTIPLIERS["gym"])))

        active_dishes = menu_dishes if menu_dishes is not None else features.get("menu_dishes")

        diet_plan = generate_diet_demand_plan(
            predicted_attendance=predicted_attendance,
            date=input_dict["date"],
            meal_type=input_dict["meal_type"],
            dishes=active_dishes,
            normal_pct=normal_pct,
            slim_pct=slim_pct,
            gym_pct=gym_pct,
            slim_mult=slim_mult,
            normal_mult=normal_mult,
            gym_mult=gym_mult,
            safety_buffer=safety_buffer,
            config=cfg,
        )

        student_counts = diet_plan.student_distribution

        explanation = (
            f"Based on historical patterns, menu preference ({input_dict['meal_preference_score']}/5), "
            f"and current hostel occupancy ({occupancy}), the ML model predicts {predicted_attendance} total students. "
            f"Under the configured diet distribution assumption ({diet_plan.diet_percentages['Normal']}% Normal, "
            f"{diet_plan.diet_percentages['Slim']}% Slim, {diet_plan.diet_percentages['Gym/Sports']}% Gym/Sports), "
            f"estimated student attendance is {student_counts['Normal']} Normal, {student_counts['Slim']} Slim, and "
            f"{student_counts['Gym/Sports']} Gym/Sports students. Applying fixed-plate portion multipliers "
            f"and a {round(safety_buffer * 100, 1)}% safety buffer determines the exact food requirements for each menu dish."
        )

        return {
            "predicted_attendance": predicted_attendance,
            "raw_model_output": round(float(raw_pred), 1),
            "safety_buffer_pct": round(safety_buffer * 100, 1),
            "buffer_portions": buffer_portions,
            "recommended_portions": recommended_portions,
            "hostel_occupancy": occupancy,
            "meal_type": input_dict["meal_type"],
            "main_dish": input_dict["main_dish"],
            "explanation": explanation,
            "input_features": input_dict,
            # Extended Fixed-Plate & Diet Distribution Attributes
            "diet_distribution": student_counts,
            "diet_percentages": diet_plan.diet_percentages,
            "portion_multipliers": diet_plan.portion_multipliers,
            "dish_demands": diet_plan.dish_demands,
            "menu_dishes": [d["dish_name"] for d in diet_plan.dish_demands],
            "menu_text": diet_plan.menu_text,
            "menu_source": diet_plan.menu_source,
            "diet_plan": diet_plan.to_dict(),
            "diet_plan_df": diet_plan.to_dataframe(),
        }


def predict_demand(
    features: Dict[str, Any],
    safety_buffer: float = 0.05,
    diet_config: Optional[Dict[str, Any]] = None,
    menu_dishes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Helper function to run single prediction with fixed-plate diet planning."""
    predictor = MessDemandPredictor()
    return predictor.predict(
        features,
        safety_buffer=safety_buffer,
        diet_config=diet_config,
        menu_dishes=menu_dishes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict mess food demand and portion planning.")
    parser.add_argument("--meal", type=str, default="Dinner", help="Meal type (Breakfast, Lunch, High Tea, Dinner)")
    parser.add_argument("--dish", type=str, default="Paneer Toofani", help="Main dish name")
    parser.add_argument("--occupancy", type=int, default=510, help="Current hostel occupancy")
    parser.add_argument("--buffer", type=float, default=0.05, help="Safety buffer ratio (e.g. 0.05 for 5 percent)")
    parser.add_argument("--exam", type=int, default=0, help="Exam period flag (0 or 1)")
    parser.add_argument("--date", type=str, default="2026-10-23", help="Service date (YYYY-MM-DD)")
    parser.add_argument("--normal_pct", type=float, default=0.70, help="Normal diet percentage (e.g. 0.70)")
    parser.add_argument("--slim_pct", type=float, default=0.15, help="Slim diet percentage (e.g. 0.15)")
    parser.add_argument("--gym_pct", type=float, default=0.15, help="Gym diet percentage (e.g. 0.15)")
    args = parser.parse_args()

    sample_input = {
        "date": args.date,
        "meal_type": args.meal,
        "main_dish": args.dish,
        "hostel_occupancy": args.occupancy,
        "is_exam_period": args.exam,
        "day_of_week": "Friday",
        "normal_diet_pct": args.normal_pct,
        "slim_diet_pct": args.slim_pct,
        "gym_diet_pct": args.gym_pct,
    }

    result = predict_demand(sample_input, safety_buffer=args.buffer)
    print("\n--- Demand Prediction Result ---")
    print(f"Date: {result['input_features']['date']} | Meal: {result['meal_type']} | Main Dish: {result['main_dish']}")
    print(f"Hostel Occupancy: {result['hostel_occupancy']}")
    print(f"Predicted Attendance: {result['predicted_attendance']} students")
    print(f"Safety Buffer: {result['safety_buffer_pct']}% (+{result['buffer_portions']} overall portions)")
    print("\n--- Diet-Based Student Distribution (Operational Assumption) ---")
    dist = result["diet_distribution"]
    pcts = result["diet_percentages"]
    print(f"Normal Diet: {pcts['Normal']}% -> {dist['Normal']} students")
    print(f"Slim Diet: {pcts['Slim']}% -> {dist['Slim']} students")
    print(f"Gym/Sports Diet: {pcts['Gym/Sports']}% -> {dist['Gym/Sports']} students")
    print(f"Sum Check: {sum(dist.values())} students (Matches total attendance: {sum(dist.values()) == result['predicted_attendance']})")

    print(f"\n--- Dynamic Menu Dishes ({result['menu_source']}) ---")
    print(f"Menu Items: {result['menu_text']}")
    print("\n--- Fixed-Plate Preparation Recommendations ---")
    df = result["diet_plan_df"]
    print(df[["Dish", "Unit", "Standard Serving (100%)", "Slim Portion (70%)", "Gym Portion (150%)", "Base Total Required", "Final Preparation Target", "Target Display"]].to_string(index=False))

    print(f"\nOperational Note: {result['explanation']}")
