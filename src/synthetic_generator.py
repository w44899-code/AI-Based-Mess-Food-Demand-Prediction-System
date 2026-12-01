"""
synthetic_generator.py
======================
Generates a realistic, chronologically ordered synthetic dataset (180 days, ~720 meal events)
for the JK Lakshmipat University (JKLU) Mess Food Demand Prediction System.

Integrates authentic JKLU academic calendar milestones (July 2026 - Jan 2027)
and authentic weekly mess menu records (21 Sept - 11 Oct 2026), alongside realistic
synthetic menu extensions, occupancy dynamics, weather patterns, and student attendance.

CRITICAL INTEGRITY PRINCIPLE:
- All temporal lag and rolling features are strictly backward-looking (prior events only).
- Target variable ('actual_attendance') is strictly excluded from historical feature inputs.
- All generated records are clearly flagged with `is_synthetic=True`.
"""

import os
import math
import datetime
import numpy as np
import pandas as pd

# Define meal slots
MEAL_TYPES = ["Breakfast", "Lunch", "High Tea", "Dinner"]

# Provisional dish preference weights (Explicitly labeled provisional, scale 1-5)
# Not measured survey data; manually assigned taste ratings for university dining.
PROVISIONAL_PREFERENCE_WEIGHTS = {
    # High preference favorites (4.45 - 4.90)
    "Masala Dosa": 4.90,
    "Kadhai Paneer": 4.85,
    "Matar Paneer": 4.80,
    "Rajma": 4.80,
    "Maggie": 4.80,
    "Chole Bhature": 4.75,
    "Honey Chilli Potato": 4.70,
    "Poha": 4.70,
    "Uttapam": 4.65,
    "Aloo Paratha": 4.65,
    "Palak Paneer": 4.50,
    "Aloo Chole Tikki": 4.50,
    "Samosa": 4.45,

    # Moderate preference regulars (3.60 - 4.35)
    "Paani Puri": 4.30,
    "Methi Thepla": 4.30,
    "Aloo Chole Puri": 4.25,
    "Idli Sambhar": 4.15,
    "Bhel Puri": 4.15,
    "Paneer Toofani": 4.05,
    "Pasta": 4.00,
    "Crispy Corn": 4.00,
    "Vada Paav": 4.00,
    "Bread Pakoda": 4.00,
    "Veg Jaipuri": 4.00,
    "Veg Upma": 3.95,
    "Moong Dal Chilla": 3.90,
    "Khaman": 3.85,
    "Kadhi Pakoda": 3.80,
    "Veg Noodles": 3.75,
    "Cutlet": 3.75,
    "Dum Aloo": 3.70,
    "Dum Biryani": 3.65,
    "White Dhokla": 3.60,
    "Malai Kofta": 3.60,

    # Lower / everyday staples (2.50 - 3.50)
    "Bhindi Do Pyaza": 3.50,
    "Veg Kofta": 3.50,
    "Achari Aloo": 3.45,
    "Mutter Masala": 3.45,
    "Kurkure Bhindi": 3.40,
    "Dal Vada": 3.40,
    "Aloo Palak": 3.35,
    "Besan Gatta": 3.30,
    "Malai Pyaz": 3.25,
    "Stuffed Tomato": 3.20,
    "Aloo Capsicum": 3.15,
    "Daal Baati Churma": 3.10,
    "Lobia Masala": 3.00,
    "Lauki Chana": 3.00,
    "Daal Pakwaan": 2.60,
    "Soyabean Masala": 2.50,
}

# Categorical grouping of dishes for analytics, filtering, and reporting
PREFERENCE_CATEGORIES = {
    "High Preference": [
        "Masala Dosa", "Kadhai Paneer", "Matar Paneer", "Rajma", "Maggie",
        "Chole Bhature", "Honey Chilli Potato", "Poha", "Uttapam", "Aloo Paratha",
        "Palak Paneer", "Aloo Chole Tikki", "Samosa",
    ],
    "Moderate Preference": [
        "Paani Puri", "Methi Thepla", "Aloo Chole Puri", "Idli Sambhar",
        "Bhel Puri", "Paneer Toofani", "Pasta", "Crispy Corn", "Vada Paav",
        "Bread Pakoda", "Veg Jaipuri", "Veg Upma", "Moong Dal Chilla",
        "Khaman", "Kadhi Pakoda", "Veg Noodles", "Cutlet", "Dum Aloo",
        "Dum Biryani", "White Dhokla", "Malai Kofta",
    ],
    "Low Preference": [
        "Bhindi Do Pyaza", "Veg Kofta", "Achari Aloo", "Mutter Masala",
        "Kurkure Bhindi", "Dal Vada", "Aloo Palak", "Besan Gatta",
        "Malai Pyaz", "Stuffed Tomato", "Aloo Capsicum", "Daal Baati Churma",
        "Lobia Masala", "Lauki Chana", "Daal Pakwaan", "Soyabean Masala",
    ],
}


def get_dish_preference_category(dish_name: str) -> str:
    """Returns the preference tier category ('High Preference', 'Moderate Preference', 'Low Preference')."""
    score = PROVISIONAL_PREFERENCE_WEIGHTS.get(dish_name, 3.75)
    if score >= 4.40:
        return "High Preference"
    elif score >= 3.60:
        return "Moderate Preference"
    else:
        return "Low Preference"


# Real menus extracted from official JKLU weekly menu PDFs
REAL_WEEKLY_MENUS = {
    # 21 Sept to 27 Sept 2026
    "2026-09-21": {
        "Breakfast": ("Moong Daal Chilla, White/Brown Bread, Butter, Jam, Cornflakes, Milk, Tea, Coffee, Fruits", "Moong Dal Chilla"),
        "Lunch": ("Veg Kolapuri, Rajma, Dahi, Rice, Rasam, Salad, Papad, Roti, Pickle", "Rajma"),
        "High Tea": ("Bread Pakoda, Tea, Coffee, Milk, Chutney", "Bread Pakoda"),
        "Dinner": ("Kadhai Paneer, Daal Makhni, Coriander Tadka Rice, Roti, Salad", "Kadhai Paneer"),
    },
    "2026-09-22": {
        "Breakfast": ("Idli Sambhar, Coconut Chutney, Bread, Butter, Milk, Tea, Fruits", "Idli Sambhar"),
        "Lunch": ("Soyabean Masala, Kale Chane, Daal, Rice, Buttermilk, Roti, Salad", "Soyabean Masala"),
        "High Tea": ("Khaman, Green Chutney, Tea, Coffee", "Khaman"),
        "Dinner": ("Malai Kofta, Dum Biryani, Boondi Raita, Roti, Salad", "Malai Kofta"),
    },
    "2026-09-23": {
        "Breakfast": ("Aloo Pyaz Paratha, Curd, Bread, Butter, Milk, Tea, Fruits", "Aloo Paratha"),
        "Lunch": ("Kurkure Bhindi, Moong Masala, Daal, Rice, Jaljeera, Roti", "Kurkure Bhindi"),
        "High Tea": ("Veg Noodles, Tea, Coffee, Milk", "Veg Noodles"),
        "Dinner": ("Matar Paneer, Mix Daal, Jeera Rice, Moong Dal Halwa, Roti", "Matar Paneer"),
    },
    "2026-09-24": {
        "Breakfast": ("Methi Thepla, Lehsun Chutney, Bread, Butter, Milk, Tea", "Methi Thepla"),
        "Lunch": ("Aloo Chole, Poori, Soyabean Rice, Sewaiya Kheer, Salad", "Aloo Chole Puri"),
        "High Tea": ("Bhelpuri, Tea, Coffee, Milk", "Bhel Puri"),
        "Dinner": ("Besan gatta, Lauki Chana, Daal Tadka, Rice, Roti", "Besan Gatta"),
    },
    "2026-09-25": {
        "Breakfast": ("Veg Upma, Coconut Chutney, Bread, Butter, Milk, Tea", "Veg Upma"),
        "Lunch": ("Honey Chilli Potato, Dahi Tadka, Daal, Rice, Roti", "Honey Chilli Potato"),
        "High Tea": ("Pasta, Tea, Coffee, Milk", "Pasta"),
        "Dinner": ("Aloo Palak, White Matar, Daal, Rice, Boondi, Egg Curry, Roti", "Aloo Palak"),
    },
    "2026-09-26": {
        "Breakfast": ("Poha, Fruits, Bread, Butter, Milk, Tea", "Poha"),
        "Lunch": ("Malai Pyaz, Sevtamatar, Daal, Rice, Buttermilk, Roti", "Malai Pyaz"),
        "High Tea": ("Samosa, Tea, Coffee, Milk", "Samosa"),
        "Dinner": ("Shahi Paneer, Daal Makhani, Jeera Rice, Roti", "Kadhai Paneer"),
    },
    "2026-09-27": {
        "Breakfast": ("Masala Dosa, Sambhar, Coconut Chutney, Bread, Butter, Milk", "Masala Dosa"),
        "Lunch": ("Kadhi Pakoda, Stuffed Tomato, Rice, Rasam, Rooafza, Roti", "Kadhi Pakoda"),
        "High Tea": ("Corn Chat, Tea, Coffee, Milk", "Crispy Corn"),
        "Dinner": ("Chole Bhature, Masala Rice, Veg Raita, Vanilla Ice Cream, Chicken, Roti", "Chole Bhature"),
    },
    # 28 Sept to 04 Oct 2026
    "2026-09-28": {
        "Breakfast": ("Aloo Pyaz Paratha, Curd, Bread, Butter, Milk, Tea, Fruits", "Aloo Paratha"),
        "Lunch": ("Bhindi Do Pyaza, Kale Chane, Daal, Rice, Nimbupaani, Roti", "Bhindi Do Pyaza"),
        "High Tea": ("Daal Vade, Tea, Coffee, Milk", "Dal Vada"),
        "Dinner": ("Palak Paneer, Daal Makhni, Jeera Rice, Roti", "Palak Paneer"),
    },
    "2026-09-29": {
        "Breakfast": ("Idli Sambhar, Coconut Chutney, Bread, Butter, Milk", "Idli Sambhar"),
        "Lunch": ("Rajma, Veg Jaipuri, Rice, Curd, Rasam, Roti", "Rajma"),
        "High Tea": ("Aloo Matar Sandwich, Tea, Coffee, Milk", "Aloo Matar Sandwich"),
        "Dinner": ("Dum Aloo, Cabbage Matar, Daal, Rice, Roti", "Dum Aloo"),
    },
    "2026-09-30": {
        "Breakfast": ("Daal Pakwaan, Bread, Butter, Milk, Tea, Fruits", "Daal Pakwaan"),
        "Lunch": ("Aloo Capsicum, Lobhia Masala, Daal, Rice, Buttermilk, Roti", "Lobia Masala"),
        "High Tea": ("Maggie, Tea, Coffee, Milk", "Maggie"),
        "Dinner": ("Matar Paneer, Mix Daal, Jeera Rice, Gulab Jamun, Egg Curry, Roti", "Matar Paneer"),
    },
    "2026-10-01": {
        "Breakfast": ("Poha, Fruits, Bread, Butter, Milk, Tea", "Poha"),
        "Lunch": ("Aloo Chole, Poori, Soyabean Rice, Rice Kheer, Roti", "Aloo Chole Puri"),
        "High Tea": ("Aloo Tikki Chaat, Tea, Coffee, Milk", "Aloo Chole Tikki"),
        "Dinner": ("Besan gatta, Lauki Chana, Daal Tadka, Rice, Roti", "Besan Gatta"),
    },
    "2026-10-02": {
        "Breakfast": ("Uttapam, Sambhar, Coconut Chutney, Bread, Butter, Milk", "Uttapam"),
        "Lunch": ("Honey Chilli Potato, Sevtamatar, Daal, Rice, Nimbupaani, Roti", "Honey Chilli Potato"),
        "High Tea": ("Vada Paav, Tea, Coffee, Milk", "Vada Paav"),
        "Dinner": ("Daal Baati Churma, Paratha, Aloo Matar, Rice", "Daal Baati Churma"),
    },
    "2026-10-03": {
        "Breakfast": ("Methi Thepla, Lehsun Chutney, Bread, Butter, Milk", "Methi Thepla"),
        "Lunch": ("Rajma, Mix Veg, Rice, Curd, Rasam, Roti", "Rajma"),
        "High Tea": ("White Dhokla, Green Chutney, Tea, Coffee", "White Dhokla"),
        "Dinner": ("Kadhai Paneer, Daal Makhani, Jeera Rice, Roti", "Kadhai Paneer"),
    },
    "2026-10-04": {
        "Breakfast": ("Masala Dosa, Sambhar, Coconut Chutney, Bread, Butter", "Masala Dosa"),
        "Lunch": ("Kadhi Pakoda, Veg Kofta, Rice, Rooafza, Roti", "Kadhi Pakoda"),
        "High Tea": ("Paani Puri, Tea, Coffee, Milk", "Paani Puri"),
        "Dinner": ("Chole Bhature, Masala Rice, Boondi Raita, Strawberry Ice Cream, Chicken, Roti", "Chole Bhature"),
    },
    # 05 Oct to 11 Oct 2026
    "2026-10-05": {
        "Breakfast": ("Aloo Paratha, Curd, Bread, Butter, Milk, Tea, Fruits", "Aloo Paratha"),
        "Lunch": ("Kurkure Bhindi, Dal Rice, Buttermilk, Lobia Masala, Roti", "Kurkure Bhindi"),
        "High Tea": ("Dal Vada, Tea, Coffee, Milk", "Dal Vada"),
        "Dinner": ("Achari Aloo, Kala Chana, Dal, Rice, Rasgulla, Roti", "Achari Aloo"),
    },
    "2026-10-06": {
        "Breakfast": ("Uttapam, Sambhar, Chutney, Bread, Butter, Milk", "Uttapam"),
        "Lunch": ("Rajma, Veg Kofta, Rice, Curd, Rasam, Roti", "Rajma"),
        "High Tea": ("Crispy Corn, Tea, Coffee, Milk", "Crispy Corn"),
        "Dinner": ("Mutter Masala, Jeera Rice, Mix Dal, Roti", "Mutter Masala"),
    },
    "2026-10-07": {
        "Breakfast": ("Poha, Bread, Butter, Milk, Tea, Fruits", "Poha"),
        "Lunch": ("Stuffed Tomato, Dal Rice, Aloo Tamatar Pyaz, Rasna, Roti", "Stuffed Tomato"),
        "High Tea": ("Bhel Puri, Tea, Coffee, Milk", "Bhel Puri"),
        "Dinner": ("Bhindi Do Pyaza, Dal Tadka, Tomato Rice, Egg Curry, Fruit Custard, Roti", "Bhindi Do Pyaza"),
    },
    "2026-10-08": {
        "Breakfast": ("Idli Sambhar, Coconut Chutney, Bread, Butter, Milk", "Idli Sambhar"),
        "Lunch": ("Honey Chilli Potato, Dal, Dahi Tadka, Nimbupani, Roti", "Honey Chilli Potato"),
        "High Tea": ("Aloo Chole Tikki, Tea, Coffee, Milk", "Aloo Chole Tikki"),
        "Dinner": ("Kadhai Paneer, Dal Makhani, Veg Biryani, Roti", "Kadhai Paneer"),
    },
    "2026-10-09": {
        "Breakfast": ("Moong Dal Chilla, Peanut Chutney, Bread, Butter, Milk", "Moong Dal Chilla"),
        "Lunch": ("Aloo Chole Puri, Soyabean Rice, Rice Kheer, Roti", "Aloo Chole Puri"),
        "High Tea": ("Samosa, Tea, Coffee, Milk", "Samosa"),
        "Dinner": ("Idli, Uttapam, Sambhar, Coconut Chutney, Plain Rice, Roti", "Uttapam"),
    },
    "2026-10-10": {
        "Breakfast": ("Methi Thepla, Bread, Butter, Milk, Tea", "Methi Thepla"),
        "Lunch": ("Rajma, Mix Veg, Rice, Curd, Rasam, Roti", "Rajma"),
        "High Tea": ("Cutlet, Tea, Coffee, Milk", "Cutlet"),
        "Dinner": ("Paneer Toofani, Green Rice, Masoor Ki Dal, Roti", "Paneer Toofani"),
    },
    "2026-10-11": {
        "Breakfast": ("Masala Dosa, Sambhar, Coconut Chutney, Bread, Butter, Milk", "Masala Dosa"),
        "Lunch": ("Kadhai Pakoda, Veg Jaipuri, Rice, Nimbu Pani, Roti", "Kadhi Pakoda"),
        "High Tea": ("Paani Puri, Tea, Coffee, Milk", "Paani Puri"),
        "Dinner": ("Chole Bhature, Masala Rice, Vanilla Ice Cream, Chicken, Rice, Roti", "Chole Bhature"),
    },
}

# Synthetic menu rotation pools (explicitly structured based on authentic JKLU mess styles)
SYNTHETIC_MENU_ROTATION = {
    "Breakfast": [
        ("Aloo Paratha, Curd, Bread, Butter, Milk, Tea, Fruits", "Aloo Paratha"),
        ("Masala Dosa, Sambhar, Coconut Chutney, Bread, Butter, Milk", "Masala Dosa"),
        ("Poha, Fruits, Bread, Butter, Milk, Tea", "Poha"),
        ("Idli Sambhar, Coconut Chutney, Bread, Butter, Milk", "Idli Sambhar"),
        ("Moong Dal Chilla, Chutney, Bread, Butter, Milk", "Moong Dal Chilla"),
        ("Methi Thepla, Lehsun Chutney, Bread, Butter, Milk", "Methi Thepla"),
        ("Uttapam, Sambhar, Coconut Chutney, Bread, Butter", "Uttapam"),
        ("Daal Pakwaan, Bread, Butter, Milk, Tea", "Daal Pakwaan"),
    ],
    "Lunch": [
        ("Rajma, Veg Jaipuri, Rice, Curd, Rasam, Roti, Salad", "Rajma"),
        ("Aloo Chole, Poori, Soyabean Rice, Rice Kheer, Roti", "Aloo Chole Puri"),
        ("Kadhi Pakoda, Veg Kofta, Rice, Buttermilk, Roti", "Kadhi Pakoda"),
        ("Honey Chilli Potato, Dal, Dahi Tadka, Rice, Roti", "Honey Chilli Potato"),
        ("Kurkure Bhindi, Dal Rice, Buttermilk, Lobia Masala, Roti", "Kurkure Bhindi"),
        ("Malai Pyaz, Sevtamatar, Daal, Rice, Buttermilk, Roti", "Malai Pyaz"),
        ("Soyabean Masala, Kale Chane, Daal, Rice, Buttermilk, Roti", "Soyabean Masala"),
        ("Stuffed Tomato, Dal Rice, Aloo Tamatar Pyaz, Rasna, Roti", "Stuffed Tomato"),
    ],
    "High Tea": [
        ("Samosa, Tea, Coffee, Milk, Chutney", "Samosa"),
        ("Paani Puri, Tea, Coffee, Milk", "Paani Puri"),
        ("Aloo Chole Tikki, Tea, Coffee, Milk", "Aloo Chole Tikki"),
        ("Dal Vada, Tea, Coffee, Milk", "Dal Vada"),
        ("Crispy Corn, Tea, Coffee, Milk", "Crispy Corn"),
        ("Bhel Puri, Tea, Coffee, Milk", "Bhel Puri"),
        ("Maggie, Tea, Coffee, Milk", "Maggie"),
        ("White Dhokla, Green Chutney, Tea, Coffee", "White Dhokla"),
        ("Pasta, Tea, Coffee, Milk", "Pasta"),
        ("Bread Pakoda, Tea, Coffee, Milk", "Bread Pakoda"),
        ("Cutlet, Tea, Coffee, Milk", "Cutlet"),
    ],
    "Dinner": [
        ("Kadhai Paneer, Daal Makhani, Jeera Rice, Roti, Salad", "Kadhai Paneer"),
        ("Chole Bhature, Masala Rice, Boondi Raita, Ice Cream, Chicken, Roti", "Chole Bhature"),
        ("Paneer Toofani, Green Rice, Masoor Ki Dal, Roti", "Paneer Toofani"),
        ("Palak Paneer, Daal Makhni, Jeera Rice, Roti", "Palak Paneer"),
        ("Matar Paneer, Mix Daal, Jeera Rice, Gulab Jamun, Roti", "Matar Paneer"),
        ("Daal Baati Churma, Paratha, Aloo Matar, Rice", "Daal Baati Churma"),
        ("Malai Kofta, Dum Biryani, Boondi Raita, Roti", "Malai Kofta"),
        ("Dum Aloo, Cabbage Matar, Daal, Rice, Roti", "Dum Aloo"),
        ("Achari Aloo, Kala Chana, Dal, Rice, Sweet, Roti", "Achari Aloo"),
        ("Besan gatta, Lauki Chana, Daal Tadka, Rice, Roti", "Besan Gatta"),
    ],
}


def get_academic_calendar_status(dt: datetime.date):
    """
    Returns exact academic milestones based on the authentic JKLU 2026-27 Odd Semester Calendar.
    """
    iso_date = dt.strftime("%Y-%m-%d")
    month, day = dt.month, dt.day
    dow = dt.weekday()  # 0=Mon, 6=Sun
    is_weekend = 1 if dow in (5, 6) else 0

    # Defaults
    is_holiday = 0
    is_exam_period = 0
    is_campus_event = 0
    campus_event_type = "None"
    class_activity_level = "Normal" if not is_weekend else "Low"

    # Specific Dates from Calendar
    if month == 8 and day == 15:
        is_holiday = 1
        campus_event_type = "Independence Day"
        class_activity_level = "Suspended"
    elif month == 8 and day == 21:
        is_campus_event = 1
        campus_event_type = "Parichay (Freshers Welcome)"
        class_activity_level = "High"
    elif month == 8 and day == 28:
        is_holiday = 1
        campus_event_type = "Raksha Bandhan"
        class_activity_level = "Suspended"
    elif month == 9 and day == 4:
        is_holiday = 1
        campus_event_type = "Janmashtami"
        class_activity_level = "Suspended"
    elif month == 9 and (14 <= day <= 15):
        is_campus_event = 1
        campus_event_type = "Engineers Day"
        class_activity_level = "High"
    elif month == 9 and (21 <= day <= 24):
        is_exam_period = 1
        campus_event_type = "Mid Term Exams"
        class_activity_level = "Exam"
    elif month == 10 and day == 2:
        is_holiday = 1
        campus_event_type = "Gandhi Jayanti"
        class_activity_level = "Suspended"
    elif month == 10 and day == 20:
        is_holiday = 1
        campus_event_type = "Vijaya Dashami"
        class_activity_level = "Suspended"
    elif month == 10 and (23 <= day <= 24):
        is_campus_event = 1
        campus_event_type = "Sabrang (Annual University Fest)"
        class_activity_level = "Fest"
    elif month == 11 and (2 <= day <= 7):
        is_holiday = 1
        campus_event_type = "Deepawali Vacation"
        class_activity_level = "Vacation"
    elif month == 11 and day == 9:
        is_holiday = 1
        campus_event_type = "Goverdhan Pooja"
        class_activity_level = "Suspended"
    elif month == 11 and day == 23:
        is_campus_event = 1
        campus_event_type = "Convocation & Founders Day"
        class_activity_level = "High"
    elif month == 11 and (30 <= day <= 30) or (month == 12 and (1 <= day <= 17)):
        is_exam_period = 1
        campus_event_type = "End Term Exams / Jury"
        class_activity_level = "Exam"
    elif month == 12 and (21 <= day <= 31) or (month == 1 and (1 <= day <= 10)):
        is_holiday = 1
        campus_event_type = "Winter Vacation"
        class_activity_level = "Vacation"

    return {
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "is_exam_period": is_exam_period,
        "is_campus_event": is_campus_event,
        "campus_event_type": campus_event_type,
        "class_activity_level": class_activity_level,
    }


def get_jaipur_weather(dt: datetime.date, rng: np.random.Generator):
    """
    Simulates realistic Jaipur weather patterns across Monsoon, Post-monsoon, and Winter.
    """
    month = dt.month
    if month in (7, 8):  # Monsoon (Hot, humid, rain showers)
        avg_temp = rng.normal(32.5, 2.0)
        rain_prob = 0.35
        rainfall = rng.exponential(12.0) if rng.random() < rain_prob else 0.0
    elif month in (9, 10):  # Post-monsoon / Autumn (Warm pleasant days, clear skies)
        avg_temp = rng.normal(29.0, 1.8)
        rain_prob = 0.08
        rainfall = rng.exponential(4.0) if rng.random() < rain_prob else 0.0
    elif month in (11, 12):  # Early Winter to Peak Winter (Cool days, chilly nights)
        avg_temp = rng.normal(19.5, 2.2)
        rainfall = rng.exponential(1.5) if rng.random() < 0.02 else 0.0
    else:  # January (Cold)
        avg_temp = rng.normal(16.0, 2.0)
        rainfall = 0.0

    return round(float(np.clip(avg_temp, 10.0, 42.0)), 1), round(float(rainfall), 1)


def simulate_occupancy(academic_info, dt: datetime.date, rng: np.random.Generator):
    """
    Simulates student hostel occupancy grounded in university dynamics:
    - Base capacity: ~520 registered residential students.
    - Vacations (Diwali, Winter): Mass exodus home (~40 to 90 remain).
    - Regular weekends: ~15-20% local students visit hometown (~410-450 remain).
    - Exams / Fests: High retention (~510-535 remain).
    """
    event_type = academic_info["campus_event_type"]
    is_weekend = academic_info["is_weekend"]

    if "Deepawali" in event_type or "Winter Vacation" in event_type:
        base = rng.normal(65, 12)
    elif academic_info["is_exam_period"]:
        base = rng.normal(515, 8)
    elif "Sabrang" in event_type:
        base = rng.normal(530, 7)
    elif is_weekend:
        base = rng.normal(430, 18)
    else:
        base = rng.normal(500, 14)

    return int(np.clip(round(base), 30, 560))


def generate_synthetic_dataset(start_date="2026-07-27", num_days=180, seed=42):
    """
    Generates a full dataset of ~180 days with 4 meals per day (~720 total meal events).
    Strictly calculates historical lag and rolling features backward in time to prevent leakage.
    """
    rng = np.random.default_rng(seed)
    start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()

    raw_records = []
    
    # Track historical attendance per meal type chronologically to build leak-free lags
    history_by_meal = {m: [] for m in MEAL_TYPES}

    for day_idx in range(num_days):
        current_dt = start_dt + datetime.timedelta(days=day_idx)
        iso_str = current_dt.strftime("%Y-%m-%d")
        dow_str = current_dt.strftime("%A")
        
        academic_info = get_academic_calendar_status(current_dt)
        temp_c, rain_mm = get_jaipur_weather(current_dt, rng)
        occupancy = simulate_occupancy(academic_info, current_dt, rng)

        for meal in MEAL_TYPES:
            # 1. Menu selection
            if iso_str in REAL_WEEKLY_MENUS and meal in REAL_WEEKLY_MENUS[iso_str]:
                menu_text, main_dish = REAL_WEEKLY_MENUS[iso_str][meal]
                menu_source = "official_signed_menu"
            else:
                # Deterministic yet diverse synthetic cycling
                rot_idx = (day_idx * 3 + MEAL_TYPES.index(meal)) % len(SYNTHETIC_MENU_ROTATION[meal])
                menu_text, main_dish = SYNTHETIC_MENU_ROTATION[meal][rot_idx]
                menu_source = "synthetic_extension"

            pref_score = PROVISIONAL_PREFERENCE_WEIGHTS.get(main_dish, 3.75)
            # Add small random variation to preference response
            effective_pref = np.clip(pref_score + rng.normal(0, 0.15), 1.0, 5.0)

            # 2. Strict backward lag computation
            meal_hist = history_by_meal[meal]
            if len(meal_hist) >= 1:
                prev_attendance = meal_hist[-1]  # Previous same-meal attendance (1 day prior)
            else:
                # Cold start default approximation (only for first day)
                prev_attendance = occupancy * 0.75

            if len(meal_hist) >= 7:
                last_week_attendance = meal_hist[-7]  # Same meal exactly 7 days ago
                rolling_7_attendance = float(np.mean(meal_hist[-7:]))  # Prior 7 days rolling mean
            elif len(meal_hist) >= 1:
                last_week_attendance = meal_hist[0]
                rolling_7_attendance = float(np.mean(meal_hist))
            else:
                last_week_attendance = prev_attendance
                rolling_7_attendance = prev_attendance

            # 3. Simulate ground-truth attendance
            # Base attendance ratio depends on meal type:
            # Lunch & Dinner are high turnout (~80-90% of present students)
            # Breakfast is ~60-75% (lower on Sunday mornings)
            # High Tea is ~50-65%
            base_ratios = {
                "Breakfast": 0.68,
                "Lunch": 0.86,
                "High Tea": 0.58,
                "Dinner": 0.88,
            }
            ratio = base_ratios[meal]

            # Adjustments
            if meal == "Breakfast" and academic_info["is_weekend"]:
                ratio -= 0.14  # Students sleep late on weekends
            if meal == "Dinner" and academic_info["is_weekend"]:
                ratio -= 0.05  # Some order out / eat snacks

            # Popular dish effect (calibrated around neutral 3.75 average)
            dish_boost = (effective_pref - 3.75) * 0.065
            ratio += dish_boost

            # Exam effect (students don't skip meals or order out as much)
            if academic_info["is_exam_period"]:
                ratio += 0.04

            # Rain effect (students stay indoors at mess rather than going out)
            if rain_mm > 5.0:
                ratio += 0.03

            # Calculate raw attendance with moderate random fluctuation
            attendance_noise = rng.normal(0, 14.0)
            target_attendance = int(round(occupancy * ratio + attendance_noise))
            target_attendance = int(np.clip(target_attendance, 5, occupancy))

            # 4. Optional operational columns (Food preparation & leftovers)
            # Mess staff prepares with an intuitive ~4-8% safety buffer
            operational_safety_buffer = rng.uniform(0.04, 0.08)
            food_prepared = math.ceil(target_attendance * (1.0 + operational_safety_buffer) + rng.normal(0, 5))
            food_prepared = max(food_prepared, target_attendance)
            leftover = max(0, food_prepared - target_attendance)

            # Store in history for future lags
            meal_hist.append(target_attendance)

            record = {
                "date": iso_str,
                "day_of_week": dow_str,
                "meal_type": meal,
                "menu_items": menu_text,
                "main_dish": main_dish,
                "meal_preference_score": round(float(pref_score), 1),
                "hostel_occupancy": occupancy,
                "is_weekend": academic_info["is_weekend"],
                "is_holiday": academic_info["is_holiday"],
                "is_exam_period": academic_info["is_exam_period"],
                "is_campus_event": academic_info["is_campus_event"],
                "campus_event_type": academic_info["campus_event_type"],
                "class_activity_level": academic_info["class_activity_level"],
                "average_temperature_c": temp_c,
                "rainfall_mm": rain_mm,
                "previous_same_meal_attendance": round(float(prev_attendance), 1),
                "same_meal_last_week_attendance": round(float(last_week_attendance), 1),
                "rolling_7_day_attendance": round(float(rolling_7_attendance), 1),
                "food_prepared_portions": food_prepared,
                "leftover_portions": leftover,
                "actual_attendance": target_attendance,
                "is_synthetic": True,
                "menu_source": menu_source,
            }
            raw_records.append(record)

    df = pd.DataFrame(raw_records)
    return df


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mess_attendance_dataset.csv")
    
    print("Generating synthetic mess attendance dataset...")
    df = generate_synthetic_dataset(start_date="2026-07-27", num_days=180, seed=42)
    df.to_csv(out_path, index=False)
    
    print(f"Generated {len(df)} records ({len(df) // 4} days) successfully!")
    print(f"Saved to: {out_path}")
    print("\nSummary Statistics:")
    print(df[["hostel_occupancy", "actual_attendance", "food_prepared_portions", "leftover_portions"]].describe())
    print("\nMenu Sources breakdown:")
    print(df["menu_source"].value_counts())
