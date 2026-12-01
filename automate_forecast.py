"""
automate_forecast.py
====================
Generates next-day automated meal demand forecast and recommended preparation portions
using the latest historical records and authentic JKLU calendar/menu schedules.
"""

import os
import datetime
import argparse
import pandas as pd
from typing import Optional

from src.predict import MessDemandPredictor
from src.synthetic_generator import (
    get_academic_calendar_status,
    get_jaipur_weather,
    REAL_WEEKLY_MENUS,
    SYNTHETIC_MENU_ROTATION,
    MEAL_TYPES,
    PROVISIONAL_PREFERENCE_WEIGHTS,
)
from src.data_loading import get_default_dataset_path


def generate_next_day_forecast(
    target_date: Optional[str] = None,
    hostel_occupancy: Optional[int] = None,
    safety_buffer: float = 0.05,
    output_path: Optional[str] = None,
):
    """
    Produces demand predictions and portion recommendations for all 4 meals of the next day.
    """
    predictor = MessDemandPredictor()
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Read latest historical dataset to extract recent lagged attendances
    data_path = get_default_dataset_path()
    df_hist = pd.read_csv(data_path) if os.path.exists(data_path) else None

    # Determine forecast date: defaults to tomorrow relative to the dataset's latest date or today
    if target_date is None:
        if df_hist is not None and "date" in df_hist.columns:
            last_date = pd.to_datetime(df_hist["date"]).max().date()
            forecast_dt = last_date + datetime.timedelta(days=1)
        else:
            forecast_dt = datetime.date.today() + datetime.timedelta(days=1)
    else:
        forecast_dt = datetime.datetime.strptime(target_date, "%Y-%m-%d").date()

    iso_date = forecast_dt.strftime("%Y-%m-%d")
    dow = forecast_dt.strftime("%A")
    academic_info = get_academic_calendar_status(forecast_dt)

    # Occupancy determination
    if hostel_occupancy is None:
        if df_hist is not None and "hostel_occupancy" in df_hist.columns:
            # Inherit last known occupancy or adjust if vacation
            if "Vacation" in academic_info["class_activity_level"]:
                occupancy = 65
            elif academic_info["is_weekend"]:
                occupancy = 430
            else:
                occupancy = int(df_hist["hostel_occupancy"].iloc[-1])
        else:
            occupancy = 500
    else:
        occupancy = hostel_occupancy

    # Simulated seasonal weather for Jaipur
    import numpy as np
    rng = np.random.default_rng(123)
    temp_c, rain_mm = get_jaipur_weather(forecast_dt, rng)

    forecast_records = []
    all_dishes_records = []
    print(f"\n=======================================================")
    print(f"AUTOMATED FORECAST FOR: {iso_date} ({dow})")
    print(f"Academic Event: {academic_info['campus_event_type']} | Class Status: {academic_info['class_activity_level']}")
    print(f"Hostel Occupancy Estimate: {occupancy} | Temp: {temp_c}°C | Rain: {rain_mm}mm")
    print(f"Operational Safety Buffer: {round(safety_buffer * 100, 1)}%")
    print(f"=======================================================\n")

    for meal in MEAL_TYPES:
        # Determine menu and main dish
        if iso_date in REAL_WEEKLY_MENUS and meal in REAL_WEEKLY_MENUS[iso_date]:
            menu_text, main_dish = REAL_WEEKLY_MENUS[iso_date][meal]
            source = "official_signed_menu"
        else:
            # Deterministic rotation based on day
            day_num = forecast_dt.timetuple().tm_yday
            rot_idx = (day_num * 3 + MEAL_TYPES.index(meal)) % len(SYNTHETIC_MENU_ROTATION[meal])
            menu_text, main_dish = SYNTHETIC_MENU_ROTATION[meal][rot_idx]
            source = "synthetic_extension"

        pref = PROVISIONAL_PREFERENCE_WEIGHTS.get(main_dish, 3.75)

        # Retrieve strictly past lag from historical records
        prev_att = None
        same_week_att = None
        rolling_att = None

        if df_hist is not None and "meal_type" in df_hist.columns and "actual_attendance" in df_hist.columns:
            meal_subset = df_hist[df_hist["meal_type"] == meal]["actual_attendance"].values
            if len(meal_subset) >= 1:
                prev_att = float(meal_subset[-1])
            if len(meal_subset) >= 7:
                same_week_att = float(meal_subset[-7])
                rolling_att = float(np.mean(meal_subset[-7:]))

        features = {
            "date": iso_date,
            "day_of_week": dow,
            "meal_type": meal,
            "main_dish": main_dish,
            "meal_preference_score": pref,
            "hostel_occupancy": occupancy,
            "is_weekend": academic_info["is_weekend"],
            "is_holiday": academic_info["is_holiday"],
            "is_exam_period": academic_info["is_exam_period"],
            "is_campus_event": academic_info["is_campus_event"],
            "campus_event_type": academic_info["campus_event_type"],
            "class_activity_level": academic_info["class_activity_level"],
            "average_temperature_c": temp_c,
            "rainfall_mm": rain_mm,
            "month": forecast_dt.month,
        }
        if prev_att is not None:
            features["previous_same_meal_attendance"] = prev_att
        if same_week_att is not None:
            features["same_meal_last_week_attendance"] = same_week_att
        if rolling_att is not None:
            features["rolling_7_day_attendance"] = rolling_att

        pred_res = predictor.predict(features, safety_buffer=safety_buffer)

        row = {
            "date": iso_date,
            "day_of_week": dow,
            "meal_type": meal,
            "main_dish": main_dish,
            "preference_score": pref,
            "menu_source": source,
            "predicted_attendance": pred_res["predicted_attendance"],
            "normal_diet_students": pred_res["diet_distribution"]["Normal"],
            "slim_diet_students": pred_res["diet_distribution"]["Slim"],
            "gym_diet_students": pred_res["diet_distribution"]["Gym/Sports"],
            "safety_buffer_pct": f"{pred_res['safety_buffer_pct']}%",
            "recommended_portions": pred_res["recommended_portions"],
            "buffer_portions": pred_res["buffer_portions"],
        }
        forecast_records.append(row)

        if "diet_plan_df" in pred_res:
            d_df = pred_res["diet_plan_df"].copy()
            d_df.insert(0, "meal_type", meal)
            d_df.insert(0, "date", iso_date)
            all_dishes_records.append(d_df)

    forecast_df = pd.DataFrame(forecast_records)
    print(forecast_df[["meal_type", "main_dish", "predicted_attendance", "normal_diet_students", "slim_diet_students", "gym_diet_students", "safety_buffer_pct", "recommended_portions"]].to_string(index=False))

    save_path = output_path or os.path.join(base_dir, "data", "processed", f"forecast_{iso_date}.csv")
    forecast_df.to_csv(save_path, index=False)
    print(f"\nSaved tomorrow's forecast to: {save_path}")

    if all_dishes_records:
        full_dishes_df = pd.concat(all_dishes_records, ignore_index=True)
        dishes_save_path = os.path.join(base_dir, "data", "processed", f"forecast_dishes_{iso_date}.csv")
        full_dishes_df.to_csv(dishes_save_path, index=False)
        print(f"Saved dish-level preparation breakdown to: {dishes_save_path}")

    return forecast_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automate next-day mess demand forecast.")
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (defaults to tomorrow)")
    parser.add_argument("--occupancy", type=int, default=None, help="Expected hostel occupancy")
    parser.add_argument("--buffer", type=float, default=0.05, help="Safety buffer ratio (e.g. 0.05 for 5 percent)")
    args = parser.parse_args()

    generate_next_day_forecast(
        target_date=args.date,
        hostel_occupancy=args.occupancy,
        safety_buffer=args.buffer,
    )
