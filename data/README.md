# Data Documentation & Provenance Guide

This directory contains datasets and raw records for the **AI-Based Mess Food Demand Prediction System** at JK Lakshmipat University (JKLU), Jaipur.

## Directory Structure

```
data/
├── raw/                 # Original source documents (Academic calendar, official weekly menu PDFs, future RFID attendance exports)
├── processed/           # Standardized, preprocessed tabular records ready for modeling
├── synthetic/           # Synthetically generated historical records for prototyping and validation
└── README.md            # This documentation
```

## 1. Raw Data Provenance

The following authentic JKLU institutional records are archived in `data/raw/`:
1. `Academic and Activity Calendar, Odd Sem 2026-27 - Final.pdf`: Official semester timeline including teaching days, mid-term examinations, festivals, annual university fest (Sabrang), Diwali break, convocation, and end-term examinations.
2. `Mess Menu 21-27 September.pdf`: Official weekly mess menu for 21–27 Sept 2026.
3. `MESS MENU 28 Sept-4 Oct.pdf`: Official weekly mess menu for 28 Sept – 04 Oct 2026.
4. `MESS_MENU 05-11_Signed.pdf`: Official weekly mess menu for 05–11 Oct 2026.

## 2. Dataset Schema (1 Row Per Meal)

Each record represents a distinct campus meal event:
- **Breakfast**: 08:00 – 09:00
- **Lunch**: 12:00 – 14:00
- **High Tea**: 17:00 – 18:00
- **Dinner**: 20:00 – 22:00

| Column Name | Category | Type | Description |
|---|---|---|---|
| `date` | Temporal | String (YYYY-MM-DD) | Date of meal service |
| `day_of_week` | Temporal | String | Monday through Sunday |
| `meal_type` | Temporal | String | `Breakfast`, `Lunch`, `High Tea`, `Dinner` |
| `menu_items` | Menu | String | Full text of items served |
| `main_dish` | Menu | String | Primary distinguishing dish (e.g. `Paneer Toofani`, `Chole Bhature`, `Rajma`) |
| `meal_preference_score` | Menu/Preference | Float (1.0 - 10.0) | Relative student preference weight (provisional baseline) |
| `hostel_occupancy` | Occupancy | Integer | Estimated/measured number of students residing on campus |
| `is_weekend` | Academic | Integer (0/1) | 1 for Saturday/Sunday, 0 otherwise |
| `is_holiday` | Academic | Integer (0/1) | 1 for gazetted/academic holiday, 0 otherwise |
| `is_exam_period` | Academic | Integer (0/1) | 1 during Mid-Term / End-Term / Jury periods, 0 otherwise |
| `is_campus_event` | Academic | Integer (0/1) | 1 during major events (Sabrang, Parichay, Engineers Day), 0 otherwise |
| `campus_event_type` | Academic | String | Specific event name or `None` |
| `class_activity_level` | Academic | String | `Normal`, `High`, `Low`, `Suspended` |
| `average_temperature_c` | Weather | Float | Average daily temperature in Jaipur (°C) |
| `rainfall_mm` | Weather | Float | Precipitation in Jaipur (mm) |
| `previous_same_meal_attendance`| Historical (Lag) | Float | Attendance of the identical meal type on the prior day (strictly lagged) |
| `same_meal_last_week_attendance`| Historical (Lag) | Float | Attendance of identical meal 7 days prior |
| `rolling_7_day_attendance` | Historical (Rolling)| Float | Rolling mean attendance for that meal over preceding 7 days |
| `food_prepared_portions` | Operational | Float (Optional) | Number of portions prepared by mess staff |
| `leftover_portions` | Operational | Float (Optional) | Unconsumed portions recorded post-meal |
| `actual_attendance` | Target | Integer | **Principal prediction target**: Ground-truth student headcount |
| `is_synthetic` | Metadata | Boolean | `True` for generated data, `False` for real institutional measurements |
| `menu_source` | Metadata | String | `official_signed_menu` or `synthetic_extension` |

## 3. How to Replace Synthetic Data with Real Data

When actual turnstile/RFID mess attendance logs or student preference surveys become available:
1. Export attendance logs as a CSV file matching the schema above.
2. Place the file in `data/raw/actual_mess_attendance.csv`.
3. Use the **Data Management** tab in the Streamlit application or execute:
   ```bash
   python -m src.data_loading --input data/raw/actual_mess_attendance.csv
   ```
4. Retrain models via:
   ```bash
   python -m src.train --data data/processed/cleaned_mess_attendance.csv
   ```
