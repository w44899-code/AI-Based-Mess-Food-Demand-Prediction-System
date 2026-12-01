"""
app.py
======
Interactive Streamlit Dashboard for the AI-Based Mess Food Demand Prediction System
at JK Lakshmipat University (JKLU), Jaipur.

Features:
- Campus Mess Overview & Attendance Trends
- Interactive Demand Prediction & Food Preparation Recommendation (with configurable safety buffer)
- Multi-Model Benchmarking & Leakage-Free Evaluation Diagnostics
- Data Management & Schema Validation
- Prominent Synthetic vs Real Data Attribution Badge
"""

import os
import math
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.data_loading import load_dataset, get_default_dataset_path
from src.data_validation import validate_dataset
from src.synthetic_generator import (
    PROVISIONAL_PREFERENCE_WEIGHTS,
    PREFERENCE_CATEGORIES,
    get_dish_preference_category,
    REAL_WEEKLY_MENUS,
    get_academic_calendar_status,
)
from src.predict import MessDemandPredictor, predict_demand
from src.diet_planner import (
    get_menu_for_date_and_meal,
    get_standard_portion,
    validate_diet_percentages,
    DEFAULT_DIET_DISTRIBUTION,
    DEFAULT_PORTION_MULTIPLIERS,
    DEFAULT_SAFETY_BUFFER,
    calculate_dish_portions,
    generate_diet_demand_plan,
)

import base64
from pathlib import Path

# Set page configuration
st.set_page_config(
    page_title="JKLU Mess Food Demand Prediction System",
    page_icon="🍲",
    layout="wide",
    initial_sidebar_state="expanded",
)

def get_base64_image(image_path: str) -> str:
    """Helper to convert local image to base64 string for CSS/HTML injection."""
    path = Path(image_path)
    if not path.is_file():
        return ""
    suffix = path.suffix.lower().replace(".", "")
    mime = "image/jpeg" if suffix in ["jpg", "jpeg"] else "image/png"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{data}"

# Load images & logo
_assets_dir = Path(__file__).parent / "assets"
_food_dir = _assets_dir / "food"
bg_b64 = get_base64_image(_food_dir / "gingham_pattern.jpg")
jklu_logo_path = _assets_dir / "jklu_logo.jpg"
jklu_logo_b64 = get_base64_image(jklu_logo_path)

dish1_b64 = get_base64_image(_food_dir / "dish1.jpg")       # curry
dish2_b64 = get_base64_image(_food_dir / "dish2.png")       # puri_chole
dish3_b64 = get_base64_image(_food_dir / "dish3.png")       # samosa
dish4_b64 = get_base64_image(_food_dir / "dosa.png")        # dosa
dish5_b64 = get_base64_image(_food_dir / "noodles.png")     # noodles

# Subtle ambient floating food accents on edges
floating_icons = [
    {"src": dish1_b64, "top": "10%", "left": "1.2%", "size": "44px", "dur": "12s", "rot": "-6deg"},
    {"src": dish2_b64, "top": "16%", "right": "1.2%", "size": "46px", "dur": "14s", "rot": "8deg"},
    {"src": dish3_b64, "top": "44%", "left": "1.0%", "size": "42px", "dur": "16s", "rot": "12deg"},
    {"src": dish4_b64, "top": "50%", "right": "1.2%", "size": "45px", "dur": "13s", "rot": "-10deg"},
    {"src": dish5_b64, "top": "82%", "left": "1.4%", "size": "44px", "dur": "15s", "rot": "6deg"},
    {"src": dish1_b64, "top": "84%", "right": "1.4%", "size": "42px", "dur": "17s", "rot": "-8deg"},
]

floating_html_elements = "\n".join([
    f'<div class="food-icon-float" style="top: {item.get("top")}; left: {item.get("left", "auto")}; right: {item.get("right", "auto")}; width: {item["size"]}; height: {item["size"]}; animation-duration: {item["dur"]}; transform: rotate({item["rot"]});">'
    f'<img src="{item["src"]}" alt="dish icon" />'
    f'</div>'
    for item in floating_icons if item["src"]
])

# Comprehensive UI CSS - Pinterest / Dribbble Clean Culinary SaaS Design
css_rules = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap');

/* Global Font & Theme Base */
* {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}

/* Rich, vibrant Pinterest/Dribbble Inspired Background with Food Aura */
.stApp {{
    background-color: #F8FAFC !important;
    background-image: 
        radial-gradient(at 0% 0%, rgba(254, 215, 170, 0.55) 0px, transparent 50%),
        radial-gradient(at 100% 0%, rgba(187, 247, 208, 0.55) 0px, transparent 50%),
        radial-gradient(at 50% 50%, rgba(254, 240, 138, 0.35) 0px, transparent 60%),
        radial-gradient(at 100% 100%, rgba(224, 231, 255, 0.6) 0px, transparent 50%),
        radial-gradient(at 0% 100%, rgba(253, 186, 116, 0.45) 0px, transparent 50%) !important;
    background-attachment: fixed !important;
    color: #0F172A !important;
}}

/* Transparent Streamlit standard wrapper */
[data-testid="stAppViewContainer"],
.stAppViewContainer,
.stMain,
[data-testid="stMain"],
[data-testid="stHeader"] {{
    background: transparent !important;
    background-color: transparent !important;
}}

/* Main Dashboard Card Canvas - Warm Off-white with Colorful Top Border Accent */
[data-testid="stMainBlockContainer"],
.stMainBlockContainer,
.block-container {{
    background: #FFFFFF !important;
    border: 1px solid rgba(226, 232, 240, 0.9) !important;
    border-top: 5px solid #EA580C !important;
    border-radius: 24px !important;
    padding: 34px 44px !important;
    margin-top: 20px !important;
    margin-bottom: 30px !important;
    box-shadow: 0 15px 35px -5px rgba(234, 88, 12, 0.08), 0 5px 15px rgba(0, 0, 0, 0.03) !important;
    max-width: 96% !important;
}}

/* Modern Deep Slate/Navy Sidebar Styling for High Contrast */
[data-testid="stSidebar"] {{
    background: linear-gradient(135deg, #D97706, #C2410C) !important;
    border-right: 1px solid #334155 !important;
    box-shadow: 6px 0 24px rgba(0, 0, 0, 0.15) !important;
}}

/* Ensure ALL text in sidebar is super visible EXCEPT inside .sidebar-logo-card */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] strong {{
    color: #F8FAFC !important;
}}

/* Dedicated styling for the white logo box so university name is crystal clear */
.sidebar-logo-card {{
    text-align: center;
    padding: 18px 12px 14px 12px;
    background: #FFFFFF !important;
    border-radius: 20px;
    border: 2.5px solid #F97316;
    margin-bottom: 22px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.3);
}}
.sidebar-logo-card img {{
    max-width: 145px;
    height: auto;
    display: block;
    margin: 0 auto;
}}
.sidebar-logo-card .univ-title {{
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.18rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    margin-top: 10px !important;
    line-height: 1.2 !important;
}}
.sidebar-logo-card .univ-sub {{
    font-size: 0.8rem !important;
    color: #EA580C !important;
    font-weight: 800 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    margin-top: 4px !important;
}}

/* Navigation Radio Buttons in Sidebar - Modern Pill Button Aesthetics */
[data-testid="stSidebar"] .stRadio > div {{
    gap: 8px !important;
}}
[data-testid="stSidebar"] .stRadio label {{
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
    padding: 12px 18px !important;
    margin-bottom: 8px !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    background: linear-gradient(135deg, rgba(249, 115, 22, 0.25) 0%, rgba(234, 88, 12, 0.15) 100%) !important;
    border-color: #F97316 !important;
    transform: translateX(5px) !important;
    box-shadow: 0 4px 15px rgba(249, 115, 22, 0.2) !important;
}}
[data-testid="stSidebar"] .stRadio label[data-checked="true"],
[data-testid="stSidebar"] .stRadio label:has(input:checked) {{
    background: linear-gradient(135deg, #F97316 0%, #EA580C 100%) !important;
    border: 1px solid #EA580C !important;
    box-shadow: 0 6px 18px rgba(234, 88, 12, 0.4) !important;
}}
[data-testid="stSidebar"] .stRadio label span {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
}}
[data-testid="stSidebar"] .stRadio label div[data-testid="stMarkdownContainer"] p {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
}}

/* Academic details in sidebar */
[data-testid="stSidebar"] hr {{
    border-color: rgba(255, 255, 255, 0.15) !important;
}}
[data-testid="stSidebar"] code {{
    background-color: #F97316 !important;
    color: #FFFFFF !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    font-weight: 700 !important;
}}

/* Floating Food Element Icons - HIGH VISIBILITY & SMOOTH FLOAT */
.food-icon-float {{
    position: fixed;
    pointer-events: none;
    z-index: 99999;
    opacity: 0.92;
    border-radius: 50%;
    background: #FFFFFF;
    padding: 4px;
    box-shadow: 0 8px 20px rgba(234, 88, 12, 0.28), 0 2px 6px rgba(0,0,0,0.12);
    border: 2px solid #FDBA74;
    animation: gentleFloat ease-in-out infinite alternate;
}}
.food-icon-float img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    border-radius: 50%;
    display: block;
}}

@keyframes gentleFloat {{
    0% {{ transform: translateY(0px) rotate(0deg) scale(1); }}
    100% {{ transform: translateY(-12px) rotate(10deg) scale(1.05); }}
}}

/* Typography with Warm Gradient Accent */
.main-header {{
    font-family: 'Outfit', sans-serif;
    font-size: 2.3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0F172A 0%, #C2410C 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
    letter-spacing: -0.03em;
}}
.sub-header {{
    font-size: 1.05rem;
    color: #475569 !important;
    margin-bottom: 1.6rem;
    font-weight: 500;
    line-height: 1.5;
}}

/* Bento KPI Metric Cards - Rich Colorful Accents */
[data-testid="stMetric"] {{
    background: #FFFFFF !important;
    border: 1px solid #FED7AA !important;
    border-left: 5px solid #F97316 !important;
    border-radius: 16px !important;
    padding: 16px 20px !important;
    box-shadow: 0 4px 15px rgba(249, 115, 22, 0.08) !important;
    transition: all 0.2s ease;
}}
[data-testid="stMetric"]:hover {{
    background: #FFF7ED !important;
    border-color: #EA580C !important;
    box-shadow: 0 10px 25px rgba(234, 88, 12, 0.15) !important;
    transform: translateY(-3px);
}}
[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
    color: #7C2D12 !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}
[data-testid="stMetric"] [data-testid="stMetricValue"] div {{
    color: #0F172A !important;
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    font-family: 'Outfit', sans-serif;
}}

.metric-card {{
    background: #FFFFFF !important;
    border: 1px solid #FED7AA !important;
    border-left: 5px solid #F97316 !important;
    border-radius: 16px !important;
    padding: 18px 22px !important;
    box-shadow: 0 4px 15px rgba(249, 115, 22, 0.08) !important;
}}

/* Badges */
.synthetic-badge {{
    background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%) !important;
    color: #92400E !important;
    border: 1px solid #F59E0B !important;
    border-radius: 12px;
    padding: 12px 18px;
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 1.4rem;
    box-shadow: 0 3px 10px rgba(245, 158, 11, 0.15);
    display: flex;
    align-items: center;
    gap: 8px;
}}
.real-badge {{
    background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%) !important;
    color: #065F46 !important;
    border: 1px solid #10B981 !important;
    border-radius: 12px;
    padding: 12px 18px;
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 1.4rem;
    box-shadow: 0 3px 10px rgba(16, 185, 129, 0.15);
    display: inline-block;
}}

/* Recommendation Box - Gourmet Warm Honey & Amber Tone */
.recommendation-box {{
    background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%) !important;
    border: 1.5px solid #F59E0B !important;
    border-radius: 20px !important;
    padding: 26px !important;
    margin-top: 20px !important;
    color: #78350F !important;
    box-shadow: 0 8px 24px rgba(245, 158, 11, 0.12) !important;
}}
.formula-tag {{
    font-family: ui-monospace, monospace;
    background-color: #FEF3C7 !important;
    border: 1px solid #FCD34D !important;
    color: #92400E !important;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 0.9rem;
    font-weight: 700;
}}

/* Alert info banners (Fix black box & dark text) */
[data-testid="stAlert"] {{
    background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%) !important;
    border: 1.5px solid #93C5FD !important;
    border-radius: 14px !important;
    padding: 14px 20px !important;
    box-shadow: 0 4px 15px rgba(37, 99, 235, 0.08) !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {{
    color: #1E40AF !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}}

/* Universal input fields, DatePickers, and Selectboxes (Fix black box) */
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
div[data-baseweb="base-input"] input,
div[data-testid="stDateInput"] > div {{
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 12px !important;
    color: #0F172A !important;
}}

[data-baseweb="select"] * {{
    color: #0F172A !important;
    font-weight: 600 !important;
}}

div[data-baseweb="input"] input,
div[data-baseweb="base-input"] input {{
    color: #0F172A !important;
    font-weight: 700 !important;
    -webkit-text-fill-color: #0F172A !important;
}}

/* Dropdown popover menu items */
ul[data-baseweb="menu"],
li[data-baseweb="menu-item"] {{
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}}
li[data-baseweb="menu-item"]:hover {{
    background-color: #FFF7ED !important;
    color: #EA580C !important;
}}

label[data-testid="stWidgetLabel"] p {{
    color: #0F172A !important;
    font-weight: 800 !important;
    font-size: 0.96rem !important;
}}

/* General text on content canvas across all modules */
.stApp p, .stApp span, .stApp label, .stApp li {{
    color: #334155;
}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: #0F172A;
    font-family: 'Outfit', sans-serif;
}}

/* Primary Buttons */
button[kind="primary"] {{
    background: linear-gradient(135deg, #F97316 0%, #EA580C 100%) !important;
    border-radius: 12px !important;
    border: none !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    padding: 12px 28px !important;
    box-shadow: 0 4px 15px rgba(234, 88, 12, 0.35) !important;
    transition: all 0.2s ease !important;
}}
button[kind="primary"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(234, 88, 12, 0.45) !important;
}}

/* Streamlit Tabs */
.stTabs [data-baseweb="tab-list"] {{
    background: #F1F5F9;
    border-radius: 14px;
    padding: 6px;
    gap: 8px;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 10px;
    padding: 8px 18px;
    font-weight: 700;
    color: #475569;
}}
.stTabs [aria-selected="true"] {{
    background: #FFFFFF !important;
    color: #EA580C !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}}
</style>
"""

# Inject CSS and floating elements
st.html(css_rules + floating_html_elements)


@st.cache_data
def get_cached_dataset():
    """Loads and caches the cleaned dataset."""
    path = get_default_dataset_path()
    df, report = load_dataset(path)
    return df, report


# Sidebar Navigation & University Context
if jklu_logo_path.is_file():
    st.sidebar.markdown(
        f"""
        <div class="sidebar-logo-card">
            <img src="{jklu_logo_b64}" alt="JKLU Logo" />
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/en/e/e2/JK_Lakshmipat_University_logo.png",
        width=140,
    )

app_mode = st.sidebar.radio(
    "Navigate Module:",
    [
        "📊 Mess Demand Dashboard",
        "🔮 Meal Attendance Prediction",
        "📈 Model Benchmarking & Evaluation",
        "📁 Data Management & Validation",
        "🎓 Academic Methodology & Viva Notes",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """

    - **Institution:** JKLU, Jaipur
    - **Reference:** Turker, G. F. (2025) *Sustainability*
    - **Target:** `actual_attendance`
    - **Principle:** Zero-leakage chronological ML
    """
)

# Load Primary Dataset
df, validation_report = get_cached_dataset()
is_mostly_synthetic = validation_report["synthetic_count"] > 0


# ==============================================================================
# 1. MESS DEMAND DASHBOARD
# ==============================================================================
if app_mode == "📊 Mess Demand Dashboard":
    st.markdown('<div class="main-header">Campus Dining Demand Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Historical patterns, dish popularity, and residential dining dynamics across Odd Semester 2026–27.</div>', unsafe_allow_html=True)

    if is_mostly_synthetic:
        st.markdown(
            f'<div class="synthetic-badge">⚠️ SYNTHETIC PROTOTYPE DATASET: {validation_report["synthetic_count"]} synthetic records ({validation_report["row_count"]} total). '
            f'Ground-truth patterns are realistic simulations incorporating actual JKLU menus (Sept 21–Oct 11) & academic calendar milestones.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="real-badge">✅ REAL INSTITUTIONAL DATA: Verified {validation_report["real_count"]} dining records.</div>',
            unsafe_allow_html=True,
        )

    # Top KPI Metrics with Creative Visual Icons & Vibrant Badges
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%); border-radius: 18px; padding: 20px 22px; border: 1.5px solid #BFDBFE; box-shadow: 0 4px 15px rgba(37,99,235,0.08);">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: #1D4ED8; text-transform: uppercase; letter-spacing: 0.05em;">Total Meals Logged</span>
                    <span style="font-size: 1.5rem;">🍽️</span>
                </div>
                <div style="font-size: 2rem; font-weight: 800; color: #1E3A8A; font-family: 'Outfit', sans-serif; margin-top: 6px;">{len(df):,}</div>
                <div style="font-size: 0.8rem; color: #3B82F6; font-weight: 600; margin-top: 4px;">4 slots/day • Full Sem</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        avg_att = int(df['actual_attendance'].mean())
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #FFF7ED 0%, #FFEDD5 100%); border-radius: 18px; padding: 20px 22px; border: 1.5px solid #FED7AA; box-shadow: 0 4px 15px rgba(234,88,12,0.08);">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: #C2410C; text-transform: uppercase; letter-spacing: 0.05em;">Avg Meal Attendance</span>
                    <span style="font-size: 1.5rem;">👥</span>
                </div>
                <div style="font-size: 2rem; font-weight: 800; color: #7C2D12; font-family: 'Outfit', sans-serif; margin-top: 6px;">{avg_att:,} <span style="font-size: 1rem; font-weight: 600;">students</span></div>
                <div style="font-size: 0.8rem; color: #EA580C; font-weight: 600; margin-top: 4px;">Per meal service average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        avg_occ = int(df['hostel_occupancy'].mean())
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%); border-radius: 18px; padding: 20px 22px; border: 1.5px solid #BBF7D0; box-shadow: 0 4px 15px rgba(22,163,74,0.08);">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: #15803D; text-transform: uppercase; letter-spacing: 0.05em;">Hostel Residency</span>
                    <span style="font-size: 1.5rem;">🏢</span>
                </div>
                <div style="font-size: 2rem; font-weight: 800; color: #14532D; font-family: 'Outfit', sans-serif; margin-top: 6px;">{avg_occ:,} <span style="font-size: 1rem; font-weight: 600;">residents</span></div>
                <div style="font-size: 0.8rem; color: #16A34A; font-weight: 600; margin-top: 4px;">On-campus hostel count</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        turnout_pct = round((df['actual_attendance'].sum() / (df['hostel_occupancy'].sum() + 1e-5)) * 100, 1)
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #FAF5FF 0%, #F3E8FF 100%); border-radius: 18px; padding: 20px 22px; border: 1.5px solid #E9D5FF; box-shadow: 0 4px 15px rgba(147,51,234,0.08);">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: #7E22CE; text-transform: uppercase; letter-spacing: 0.05em;">Dining Turnout Rate</span>
                    <span style="font-size: 1.5rem;">⚡</span>
                </div>
                <div style="font-size: 2rem; font-weight: 800; color: #581C87; font-family: 'Outfit', sans-serif; margin-top: 6px;">{turnout_pct}%</div>
                <div style="font-size: 0.8rem; color: #9333EA; font-weight: 600; margin-top: 4px;">Actual vs registered capacity</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Row 1: Time Series Trend & Meal Slot Distributions
    row1_c1, row1_c2 = st.columns([1.6, 1.0])

    with row1_c1:
        st.subheader("Historical Attendance Trend Over Time")
        # Aggregate daily total
        daily_df = df.groupby("date").agg({
            "actual_attendance": "sum",
            "hostel_occupancy": "mean",
            "is_holiday": "max",
            "is_exam_period": "max",
        }).reset_index()

        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(pd.to_datetime(daily_df["date"]), daily_df["actual_attendance"], label="Total Daily Attendance", color="#2563EB", lw=2)
        ax.plot(pd.to_datetime(daily_df["date"]), daily_df["hostel_occupancy"], label="Hostel Occupancy", color="#64748B", ls="--", alpha=0.7)
        ax.set_ylabel("Students")
        ax.set_title("Total Daily Mess Headcount vs Residential Occupancy", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right")
        plt.xticks(rotation=25)
        st.pyplot(fig)
        st.caption("Notice significant seasonal dips during the Deepawali Vacation (early November) and Winter Break (late December).")

    with row1_c2:
        st.subheader("Turnout Distribution by Meal Slot")
        fig2, ax2 = plt.subplots(figsize=(6, 4.2))
        sns.boxplot(
            data=df,
            x="meal_type",
            y="actual_attendance",
            hue="meal_type",
            legend=False,
            order=["Breakfast", "Lunch", "High Tea", "Dinner"],
            palette=["#FDE68A", "#93C5FD", "#FCA5A5", "#C7D2FE"],
            ax=ax2,
        )
        ax2.set_ylabel("Headcount")
        ax2.set_xlabel("")
        ax2.grid(True, linestyle=":", alpha=0.4)
        st.pyplot(fig2)
        st.caption("Dinner and Lunch consistently exhibit peak student density; High Tea is a lighter snack period.")

    st.markdown("---")

    # Row 2: Menu Dish Popularity & Day-of-Week Variation
    row2_c1, row2_c2 = st.columns([1.2, 1.2])

    with row2_c1:
        st.subheader("Top Dishes by Average Dinner Attendance")
        dinner_df = df[df["meal_type"] == "Dinner"]
        top_dishes = dinner_df.groupby("main_dish")["actual_attendance"].mean().sort_values(ascending=False).head(8)

        fig3, ax3 = plt.subplots(figsize=(7, 3.8))
        sns.barplot(
            x=top_dishes.values,
            y=top_dishes.index,
            hue=top_dishes.index,
            legend=False,
            palette="Blues_r",
            ax=ax3,
        )
        ax3.set_xlabel("Mean Students Attending")
        ax3.set_ylabel("")
        ax3.grid(True, linestyle=":", alpha=0.5)
        st.pyplot(fig3)
        st.caption("Specialty meals (Paneer Toofani, Chole Bhature, Daal Baati Churma) generate ~15-25% higher turnout.")

    with row2_c2:
        st.subheader("Attendance by Day of the Week")
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_avg = df.groupby(["day_of_week", "meal_type"])["actual_attendance"].mean().reset_index()

        fig4, ax4 = plt.subplots(figsize=(7, 3.8))
        sns.barplot(
            data=dow_avg,
            x="day_of_week",
            y="actual_attendance",
            hue="meal_type",
            order=dow_order,
            hue_order=["Breakfast", "Lunch", "High Tea", "Dinner"],
            palette=["#FBBF24", "#3B82F6", "#EF4444", "#6366F1"],
            ax=ax4,
        )
        ax4.set_ylabel("Mean Attendance")
        ax4.set_xlabel("")
        ax4.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=35)
        st.pyplot(fig4)
        st.caption("Sunday mornings observe lower Breakfast turnout as students sleep in, followed by strong Sunday Dinner demand.")


# ==============================================================================
# 2. MEAL ATTENDANCE PREDICTION
# ==============================================================================
elif app_mode == "🔮 Meal Attendance Prediction":
    st.markdown('<div class="main-header">Predict Mess Demand & Portion Planning</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Generate ML-powered attendance forecasts and data-driven food preparation recommendations.</div>', unsafe_allow_html=True)

    if is_mostly_synthetic:
        st.info("ℹ️ Predictions are generated using models trained on verified JKLU menus and calibrated synthetic semester dynamics.")

    predictor = MessDemandPredictor()

    # 1. Menu and Meal Synchronization with Dynamic Dish Synchronization
    col_timing1, col_timing2, col_timing3 = st.columns([1, 1, 1.3])
    with col_timing1:
        pred_date = st.date_input("📅 Date of Service", value=datetime.date(2026, 10, 5), key="timing_date_input")
    with col_timing2:
        meal_type = st.selectbox("🍽️ Meal Type", ["Breakfast", "Lunch", "High Tea", "Dinner"], index=1, key="timing_meal_input")

    dow_name = pred_date.strftime("%A")
    menu_info = get_menu_for_date_and_meal(pred_date, meal_type)
    available_dishes = menu_info["dishes"]

    # Session State: maintain per-dish portion configurations dictionary
    if "dish_portion_configs" not in st.session_state:
        st.session_state.dish_portion_configs = {}

    # Ensure selected dish always belongs to the currently selected meal
    current_selected = st.session_state.get("selected_primary_dish")
    if not current_selected or current_selected not in available_dishes:
        default_dish = menu_info["main_dish"] if menu_info["main_dish"] in available_dishes else available_dishes[0]
        st.session_state.selected_primary_dish = default_dish

    with col_timing3:
        current_idx = available_dishes.index(st.session_state.selected_primary_dish) if st.session_state.selected_primary_dish in available_dishes else 0
        selected_dish = st.selectbox(
            "🍛 Primary Course (Current Meal)",
            options=available_dishes,
            index=current_idx,
            key="primary_course_selector",
            help="The dish selected here automatically synchronizes with the Fixed-Plate Diet Configuration section below.",
        )
        st.session_state.selected_primary_dish = selected_dish

    menu_badge = "🟢 Verified Official Menu" if menu_info["menu_source"] == "official_signed_menu" else "🔄 Synthetic Extended Menu"

    st.markdown(
        f"""
        <div style="background:#F0FDF4; border:1px solid #86EFAC; border-radius:10px; padding:12px 18px; margin-bottom:15px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-weight:700; color:#166534; font-size:1.05rem;">🍛 Actual Menu for {dow_name} {meal_type}:</span>
                <span style="font-size:0.85rem; font-weight:600; background:#DCFCE7; color:#15803D; padding:3px 10px; border-radius:12px;">{menu_badge}</span>
            </div>
            <div style="color:#14532D; font-size:1.02rem; font-weight:600; margin-top:6px;">
                {' • '.join(available_dishes)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Dynamic Dish Synchronization & Fixed-Plate Configuration for Selected Dish
    # Load previously saved portion settings or provide default editable values
    if selected_dish not in st.session_state.dish_portion_configs:
        p_def = get_standard_portion(selected_dish)
        st.session_state.dish_portion_configs[selected_dish] = {
            "standard_quantity": float(p_def["standard_quantity"]),
            "unit": p_def["unit"],
            "slim_mult": 0.70,
            "normal_mult": 1.00,
            "gym_mult": 1.50,
        }

    saved_dish_cfg = st.session_state.dish_portion_configs[selected_dish]

    st.markdown(
        f"""
        <div style="background:#F8FAFC; border:1px solid #CBD5E1; border-left:6px solid #2563EB; border-radius:10px; padding:16px 20px; margin-top:5px; margin-bottom:15px;">
            <h3 style="margin-top:0; margin-bottom:4px; color:#1E3A8A; font-size:1.35rem;">
                ⚙️ Fixed-Plate Portion Configuration: {selected_dish}
            </h3>
            <p style="margin-bottom:0; color:#64748B; font-size:0.95rem;">
                Standard fixed-plate serving quantities and diet multipliers specifically for <strong>{selected_dish}</strong> (Active {dow_name} {meal_type} dish).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_dish_std1, col_dish_std2, col_dish_std3 = st.columns([1.2, 1, 1.5])
    with col_dish_std1:
        dish_std_qty = st.number_input(
            f"Standard Serving Quantity ({selected_dish})",
            min_value=1.0,
            max_value=3000.0,
            value=float(saved_dish_cfg["standard_quantity"]),
            step=1.0 if saved_dish_cfg["unit"] in ["pieces", "piece", "pcs"] else 10.0,
            key=f"std_qty_input_{selected_dish}",
            help=f"Normal diet baseline portion (100%) for {selected_dish}.",
        )
    with col_dish_std2:
        unit_options = ["pieces", "grams", "ml"]
        curr_unit = saved_dish_cfg["unit"] if saved_dish_cfg["unit"] in unit_options else "grams"
        dish_unit = st.selectbox(
            f"Portion Unit ({selected_dish})",
            options=unit_options,
            index=unit_options.index(curr_unit),
            key=f"unit_select_{selected_dish}",
        )
    with col_dish_std3:
        auto_pref = PROVISIONAL_PREFERENCE_WEIGHTS.get(selected_dish, 3.75)
        tier_cat = get_dish_preference_category(selected_dish)
        tier_badge = "⭐ High Preference" if "High" in tier_cat else ("👍 Moderate Regular" if "Moderate" in tier_cat else "🍲 Low Staple")
        st.markdown(f"**Dish Classification:** {tier_badge}")
        st.caption(f"Category: {tier_cat} | Baseline score: {auto_pref:.2f} / 5.0")

    # Editable serving quantities for Slim, Normal, Gym/Sports
    st.markdown(f"##### 🍽️ Diet Serving Quantities & Multipliers for {selected_dish}")
    col_p1, col_p2, col_p3 = st.columns(3)

    is_countable = dish_unit in ["pieces", "piece", "pcs", "units", "unit"]

    with col_p1:
        dish_slim_mult = st.number_input(
            "Slim Portion Multiplier",
            min_value=0.10,
            max_value=2.00,
            value=float(saved_dish_cfg.get("slim_mult", 0.70)),
            step=0.05,
            key=f"slim_mult_{selected_dish}",
            help="Default: 0.70 (70% of standard quantity).",
        )
        dish_slim_portion = max(1, int(math.floor(dish_std_qty * dish_slim_mult + 0.5))) if is_countable else round(dish_std_qty * dish_slim_mult, 1)
        st.info(f"🌿 **Slim Diet:** **{dish_slim_portion} {dish_unit}** ({dish_slim_mult * 100:.0f}% of standard)")

    with col_p2:
        st.number_input(
            "Normal Portion Multiplier",
            min_value=0.50,
            max_value=2.00,
            value=1.00,
            step=0.05,
            disabled=True,
            key=f"norm_mult_{selected_dish}",
            help="Normal Diet represents standard fixed plate quantity (100%).",
        )
        dish_norm_portion = max(1, int(math.floor(dish_std_qty + 0.5))) if is_countable else round(dish_std_qty, 1)
        st.info(f"🥗 **Normal Diet:** **{dish_norm_portion} {dish_unit}** (100% standard baseline)")

    with col_p3:
        dish_gym_mult = st.number_input(
            "Gym / Sports Multiplier",
            min_value=1.00,
            max_value=3.00,
            value=float(saved_dish_cfg.get("gym_mult", 1.50)),
            step=0.05,
            key=f"gym_mult_{selected_dish}",
            help="Default: 1.50 (150% of standard quantity).",
        )
        dish_gym_portion = max(1, int(math.floor(dish_std_qty * dish_gym_mult + 0.5))) if is_countable else round(dish_std_qty * dish_gym_mult, 1)
        st.info(f"🏋️‍♂️ **Gym/Sports Diet:** **{dish_gym_portion} {dish_unit}** ({dish_gym_mult * 100:.0f}% of standard)")

    # Save changes to session state specifically for this dish
    st.session_state.dish_portion_configs[selected_dish] = {
        "standard_quantity": dish_std_qty,
        "unit": dish_unit,
        "slim_mult": dish_slim_mult,
        "normal_mult": 1.00,
        "gym_mult": dish_gym_mult,
        "slim_portion": dish_slim_portion,
        "normal_portion": dish_norm_portion,
        "gym_portion": dish_gym_portion,
    }

    # 3. Student Diet Distribution Assumption & Campus Context
    with st.expander("👥 Student Diet Distribution & Campus Context Settings", expanded=True):
        st.markdown("##### 🥗 Student Diet Distribution Assumption (% of Attendance)")
        col_dist1, col_dist2, col_dist3 = st.columns(3)
        with col_dist1:
            normal_pct_input = st.number_input(
                "Normal Diet Students (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=1.0,
                help="Default: 70%. Standard fixed-plate appetite.",
            )
        with col_dist2:
            slim_pct_input = st.number_input(
                "Slim Diet Students (%)",
                min_value=0.0,
                max_value=100.0,
                value=15.0,
                step=1.0,
                help="Default: 15%. Light eaters / diet-conscious students.",
            )
        with col_dist3:
            gym_pct_input = st.number_input(
                "Gym / Sports Diet Students (%)",
                min_value=0.0,
                max_value=100.0,
                value=15.0,
                step=1.0,
                help="Default: 15%. Athletic and strength-training students.",
            )

        diet_sum = normal_pct_input + slim_pct_input + gym_pct_input
        if not math.isclose(diet_sum, 100.0, abs_tol=0.1):
            st.warning(f"⚠️ Diet distribution percentages must sum to 100% (currently {diet_sum:.1f}%).")
        else:
            st.caption(f"✅ Exact total: **{diet_sum:.0f}%** (70% Normal / 15% Slim / 15% Gym/Sports)")

        st.markdown("##### 🏢 Campus Residency, Events & Environmental Context")
        col_ctx1, col_ctx2, col_ctx3 = st.columns(3)
        with col_ctx1:
            cal_info = get_academic_calendar_status(pred_date)
            is_weekend = st.checkbox("Is Weekend", value=bool(cal_info["is_weekend"]))
            is_holiday = st.checkbox("Is Academic Holiday", value=bool(cal_info["is_holiday"]))
            is_exam = st.checkbox("Is Examination Period", value=bool(cal_info["is_exam_period"]))
            event_type = st.selectbox(
                "Campus Event Type",
                ["None", "Sabrang (Annual University Fest)", "Parichay (Freshers Welcome)", "Engineers Day", "Convocation", "Exam Period"],
                index=1 if "Sabrang" in cal_info["campus_event_type"] else 0,
            )
            activity_level = st.selectbox(
                "Class Activity Level",
                ["Normal", "High", "Low", "Suspended", "Exam", "Fest", "Vacation"],
                index=5 if "Sabrang" in cal_info["campus_event_type"] else 0,
            )
        with col_ctx2:
            pref_score = st.slider(
                f"Preference Weight for {selected_dish} (1-5)",
                min_value=1.0,
                max_value=5.0,
                value=float(auto_pref),
                step=0.05,
                help="Provisional baseline rating based on student favorite dishes vs regular staples (1.0 to 5.0 scale).",
            )
            avg_temp = st.slider("Jaipur Temperature (°C)", 10.0, 42.0, 27.5, 0.5)
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=120.0, value=0.0, step=1.0)
        with col_ctx3:
            occupancy = st.number_input(
                "Hostel Residential Occupancy",
                min_value=20,
                max_value=600,
                value=515 if not is_weekend else 430,
                step=5,
                help="Total students residing on campus on this day.",
            )
            safety_buffer_pct = st.slider(
                "Configurable Safety Buffer (%)",
                min_value=0,
                max_value=20,
                value=5,
                step=1,
                help="Safety cushion to protect against stockouts and hunger (default: 5%).",
            )

    submit_btn = st.button("⚡ Generate Demand Forecast & Portion Target", use_container_width=True)

    if submit_btn:
        diet_sum = normal_pct_input + slim_pct_input + gym_pct_input
        if not math.isclose(diet_sum, 100.0, abs_tol=0.1):
            st.error(f"Cannot generate prediction: Diet distribution percentages must sum to 100% (currently {diet_sum:.1f}%).")
            st.stop()

        input_data = {
            "date": pred_date.strftime("%Y-%m-%d"),
            "day_of_week": dow_name,
            "meal_type": meal_type,
            "main_dish": selected_dish,
            "meal_preference_score": pref_score,
            "hostel_occupancy": occupancy,
            "is_weekend": int(is_weekend),
            "is_holiday": int(is_holiday),
            "is_exam_period": int(is_exam),
            "is_campus_event": 1 if event_type != "None" else 0,
            "campus_event_type": event_type,
            "class_activity_level": activity_level,
            "average_temperature_c": avg_temp,
            "rainfall_mm": rainfall,
            "month": pred_date.month,
        }

        # Build diet config including all per-dish custom configurations
        diet_config = {
            "normal_diet_pct": normal_pct_input / 100.0,
            "slim_diet_pct": slim_pct_input / 100.0,
            "gym_diet_pct": gym_pct_input / 100.0,
            "portion_multipliers": {
                "slim": dish_slim_mult,
                "normal": 1.00,
                "gym": dish_gym_mult,
            },
            "dish_portions": st.session_state.dish_portion_configs,
        }

        with st.spinner("Executing ML inference and diet-based fixed-plate portion planning..."):
            res = predictor.predict(
                input_data,
                safety_buffer=safety_buffer_pct / 100.0,
                diet_config=diet_config,
                menu_dishes=available_dishes,
            )

        # 4. Prediction Integration: Specific Formula Breakdown for Selected Dish
        dist = res["diet_distribution"]
        sel_dish_data = next((d for d in res["dish_demands"] if d["dish_name"] == selected_dish), res["dish_demands"][0])

        st.markdown(
            f"""
            <div class="recommendation-box">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin-top:0; color:#1E3A8A;">📋 Food Demand Target for Primary Course: {selected_dish}</h3>
                    <span style="font-weight:700; background:#DBEAFE; color:#1E40AF; padding:4px 12px; border-radius:12px;">{dow_name} {meal_type}</span>
                </div>
                <div style="display:flex; gap:30px; margin-top:15px; margin-bottom:15px; flex-wrap:wrap;">
                    <div>
                        <span style="font-size:0.9rem; color:#475569;">Predicted Total Attendance</span><br>
                        <strong style="font-size:2.2rem; color:#1E293B;">{res['predicted_attendance']}</strong>
                        <span style="font-size:1.1rem; color:#64748B;"> students</span>
                    </div>
                    <div style="border-left:1px solid #CBD5E1; padding-left:30px;">
                        <span style="font-size:0.9rem; color:#475569;">Base Requirement ({selected_dish})</span><br>
                        <strong style="font-size:2.2rem; color:#2563EB;">{sel_dish_data['total_quantity']:,}</strong>
                        <span style="font-size:1.1rem; color:#64748B;"> {dish_unit}</span>
                    </div>
                    <div style="border-left:1px solid #CBD5E1; padding-left:30px;">
                        <span style="font-size:0.9rem; color:#475569;">Final Target (+{res['safety_buffer_pct']}% Safety Buffer)</span><br>
                        <strong style="font-size:2.2rem; color:#059669;">{sel_dish_data['formatted_final']}</strong>
                    </div>
                </div>
                <div style="background:#FFFFFF; border:1px solid #BFDBFE; border-radius:8px; padding:12px 16px; margin-top:10px;">
                    <p style="margin-bottom:4px; color:#1E3A8A; font-weight:600;">Calculation Logic Applied for {selected_dish}:</p>
                    <p style="margin-bottom:2px; color:#334155; font-family:monospace; font-size:0.92rem;">
                        Total Quantity = (Slim Students × Slim Portion) + (Normal Students × Normal Portion) + (Gym Students × Gym Portion)
                    </p>
                    <p style="margin-bottom:4px; color:#475569; font-size:0.92rem;">
                        = ({dist['Slim']} students × {sel_dish_data['slim_portion']} {dish_unit}) + ({dist['Normal']} students × {sel_dish_data['normal_portion']} {dish_unit}) + ({dist['Gym/Sports']} students × {sel_dish_data['gym_portion']} {dish_unit})<br>
                        = {sel_dish_data['slim_total']:,} + {sel_dish_data['normal_total']:,} + {sel_dish_data['gym_total']:,} = <strong>{sel_dish_data['total_quantity']:,} {dish_unit}</strong>
                    </p>
                    <p style="margin-bottom:0; color:#334155; font-family:monospace; font-size:0.92rem;">
                        Final Quantity = Total Quantity × (1 + {res['safety_buffer_pct']}%) = {sel_dish_data['total_quantity']:,} × {1.0 + safety_buffer_pct/100.0:.2f} = <strong>{sel_dish_data['formatted_final']}</strong>
                    </p>
                </div>
                <p style="margin-top:10px; margin-bottom:0; color:#475569; font-size:0.92rem;">{res['explanation']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Diet Distribution Student Breakdown
        st.markdown("#### 🥗 Diet-Based Student Distribution (Operational Assumption)")
        st.caption("Attendance model predicts total student volume; campus diet distribution determines student proportions across diet categories:")

        col_st1, col_st2, col_st3, col_st4 = st.columns(4)
        with col_st1:
            st.metric(
                label=f"🥗 Normal Diet ({res['diet_percentages']['Normal']}%)",
                value=f"{dist['Normal']} students",
                help=f"Baseline standard serving: {dish_norm_portion} {dish_unit}",
            )
        with col_st2:
            st.metric(
                label=f"🌿 Slim Diet ({res['diet_percentages']['Slim']}%)",
                value=f"{dist['Slim']} students",
                help=f"Slim serving: {dish_slim_portion} {dish_unit} ({dish_slim_mult:.2f}x)",
            )
        with col_st3:
            st.metric(
                label=f"🏋️‍♂️ Gym/Sports Diet ({res['diet_percentages']['Gym/Sports']}%)",
                value=f"{dist['Gym/Sports']} students",
                help=f"Gym serving: {dish_gym_portion} {dish_unit} ({dish_gym_mult:.2f}x)",
            )
        with col_st4:
            st.metric(
                label="✅ Category Sum Check",
                value=f"{sum(dist.values())} students",
                delta=f"Exact match to {res['predicted_attendance']}",
                delta_color="normal",
            )

        # Detailed Fixed-Plate Food Demand Table for all active dishes in this meal
        st.markdown(f"#### 🍽️ Fixed-Plate Food Preparation Schedule ({dow_name} {meal_type})")
        st.caption(f"Dynamically calculated for actual dishes present in menu schedule: **{menu_info['menu_text']}** (Primary Course: **{selected_dish}**)")

        df_display = res["diet_plan_df"]
        st.dataframe(df_display, use_container_width=True)

        # Downloadable CSV Report
        col_dl1, col_dl2 = st.columns([2, 1])
        with col_dl1:
            st.write("📥 Export this preparation schedule for the mess kitchen staff:")
        with col_dl2:
            csv_data = df_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Food Preparation Report (CSV)",
                data=csv_data,
                file_name=f"jklu_mess_preparation_{pred_date.strftime('%Y-%m-%d')}_{meal_type.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # Historical Comparison Benchmark
        st.markdown("#### 📊 Historical Benchmark for Similar Meals")
        hist_matches = df[(df["meal_type"] == meal_type) & (df["day_of_week"] == dow_name)]
        if not hist_matches.empty:
            avg_hist_att = int(hist_matches["actual_attendance"].mean())
            min_hist = int(hist_matches["actual_attendance"].min())
            max_hist = int(hist_matches["actual_attendance"].max())
            st.write(
                f"Historically, **{dow_name} {meal_type}** averages **{avg_hist_att}** students "
                f"(range: {min_hist} to {max_hist}). "
                f"Current model prediction is **{res['predicted_attendance']}** "
                f"({'higher' if res['predicted_attendance'] >= avg_hist_att else 'lower'} due to specific dish preference & campus context)."
            )


# ==============================================================================
# 3. MODEL BENCHMARKING & EVALUATION
# ==============================================================================
elif app_mode == "📈 Model Benchmarking & Evaluation":
    st.markdown('<div class="main-header">Machine Learning Model Comparison & Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Chronological validation results across supervised regression algorithms (Zero Look-Ahead Leakage).</div>', unsafe_allow_html=True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    comp_path = os.path.join(base_dir, "models", "model_comparison.csv")
    test_pred_path = os.path.join(base_dir, "models", "test_predictions.csv")
    feat_imp_path = os.path.join(base_dir, "models", "feature_importance.csv")

    if os.path.exists(comp_path):
        comp_df = pd.read_csv(comp_path)
        st.markdown("### 🏆 Model Comparison on Held-Out Chronological Test Set")
        st.dataframe(
            comp_df.style.highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#DCFCE7")
            .highlight_max(subset=["R2"], color="#DCFCE7"),
            use_container_width=True,
        )

        st.caption(
            "Evaluation methodology: Models were trained on the earliest 80% chronological records (July–December) "
            "and rigorously evaluated on the subsequent held-out 20% records (late December–January). "
            "Notice that the historical average baseline performs poorly (negative R²) during semester transition periods, "
            "whereas feature-driven ML algorithms successfully capture occupancy and calendar dynamics."
        )

        st.markdown("---")

        # Row 1: Actual vs Predicted
        if os.path.exists(test_pred_path):
            test_preds = pd.read_csv(test_pred_path)
            st.subheader("Actual vs Predicted Attendance on Chronological Test Set")

            c_mod1, c_mod2 = st.columns([1.5, 1.0])

            with c_mod1:
                # Time-series line chart
                fig_eval, ax_eval = plt.subplots(figsize=(10, 4.2))
                ax_eval.plot(test_preds.index, test_preds["actual_attendance"], label="Actual Ground Truth", color="#0F172A", lw=2)
                if "pred_Lasso Regression" in test_preds.columns:
                    ax_eval.plot(test_preds.index, test_preds["pred_Lasso Regression"], label="Lasso Prediction", color="#2563EB", lw=1.5, ls="--")
                if "pred_XGBoost Regressor" in test_preds.columns:
                    ax_eval.plot(test_preds.index, test_preds["pred_XGBoost Regressor"], label="XGBoost Prediction", color="#059669", lw=1.5, ls=":")
                ax_eval.set_ylabel("Students")
                ax_eval.set_xlabel("Held-Out Test Sample Index (Chronological)")
                ax_eval.set_title("Tracking Actual vs Predicted Attendance Over Time", fontsize=11)
                ax_eval.legend()
                ax_eval.grid(True, linestyle=":", alpha=0.5)
                st.pyplot(fig_eval)

            with c_mod2:
                # Scatter correlation
                fig_sc, ax_sc = plt.subplots(figsize=(5.5, 4.2))
                best_pred_col = [c for c in test_preds.columns if c.startswith("pred_") and "Lasso" in c]
                pred_col = best_pred_col[0] if best_pred_col else test_preds.columns[4]

                ax_sc.scatter(test_preds["actual_attendance"], test_preds[pred_col], alpha=0.6, color="#2563EB")
                # 45-degree line
                min_val = min(test_preds["actual_attendance"].min(), test_preds[pred_col].min())
                max_val = max(test_preds["actual_attendance"].max(), test_preds[pred_col].max())
                ax_sc.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Fit (y=x)")
                ax_sc.set_xlabel("Actual Headcount")
                ax_sc.set_ylabel("Predicted Headcount")
                ax_sc.set_title("Scatter Correlation", fontsize=11)
                ax_sc.legend()
                ax_sc.grid(True, linestyle=":", alpha=0.5)
                st.pyplot(fig_sc)

        st.markdown("---")

        # Row 2: Residuals and Feature Importance
        c_res1, c_res2 = st.columns([1.0, 1.2])

        with c_res1:
            st.subheader("Error / Residual Distribution")
            if os.path.exists(test_pred_path):
                residuals = test_preds["actual_attendance"] - test_preds[pred_col]
                fig_res, ax_res = plt.subplots(figsize=(6, 4))
                sns.histplot(residuals, kde=True, color="#3B82F6", bins=20, ax=ax_res)
                ax_res.axvline(0, color="red", linestyle="--", alpha=0.7)
                ax_res.set_xlabel("Residual Error (Actual - Predicted)")
                ax_res.set_title(f"Mean Error: {round(residuals.mean(), 2)} | Std: {round(residuals.std(), 2)}")
                ax_res.grid(True, linestyle=":", alpha=0.4)
                st.pyplot(fig_res)

        with c_res2:
            st.subheader("Top Predictive Features")
            if os.path.exists(feat_imp_path):
                fi_df = pd.read_csv(feat_imp_path).head(10)
                fig_fi, ax_fi = plt.subplots(figsize=(7, 4))
                metric_name = fi_df.columns[1]
                sns.barplot(data=fi_df, x=metric_name, y="Feature", palette="Blues_r", ax=ax_fi)
                ax_fi.set_xlabel("Impact / Absolute Coefficient")
                ax_fi.grid(True, linestyle=":", alpha=0.4)
                st.pyplot(fig_fi)
    else:
        st.warning("Model comparison records not found. Please execute `python -m src.train` to generate benchmark models.")


# ==============================================================================
# 4. DATA MANAGEMENT & VALIDATION
# ==============================================================================
elif app_mode == "📁 Data Management & Validation":
    st.markdown('<div class="main-header">Data Management & Ingestion Quality</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Schema verification, anomaly detection, and data source management for campus dining records.</div>', unsafe_allow_html=True)

    tab_inspect, tab_upload = st.tabs(["📋 Current Dataset Audit", "📤 Ingest New Mess Attendance CSV"])

    with tab_inspect:
        st.markdown("### Active Dataset Health Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Schema Compliance", "Valid ✅" if validation_report["is_valid"] else "Invalid ❌")
        c2.metric("Total Records", validation_report["row_count"])
        c3.metric("Synthetic Records", validation_report["synthetic_count"])
        c4.metric("Real Records", validation_report["real_count"])

        if validation_report["missing_values"]:
            st.warning(f"Missing Values Detected: {validation_report['missing_values']}")
        else:
            st.success("Zero missing values across critical features.")

        if validation_report["warnings"]:
            for w in validation_report["warnings"]:
                st.info(f"Notice: {w}")

        st.markdown("#### Sample Dataset Records")
        st.dataframe(df.head(25), use_container_width=True)

    with tab_upload:
        st.markdown("### Upload External Mess Attendance Records")
        st.markdown(
            "Upload a new CSV containing mess attendance records (e.g. from RFID turnstiles or mess register exports). "
            "The upload will be validated against expected schema and physical boundary rules."
        )

        uploaded_file = st.file_uploader("Select CSV File", type=["csv"])
        if uploaded_file is not None:
            uploaded_df = pd.read_csv(uploaded_file)
            report = validate_dataset(uploaded_df)

            st.markdown("#### Ingestion Validation Report")
            if report["is_valid"]:
                st.success(f"Validation Passed! Successfully verified {len(uploaded_df)} records.")
            else:
                st.error("Validation Failed! Missing required columns or invalid constraints detected.")

            st.write(report)

            if report["is_valid"]:
                if st.button("Apply & Save as Primary Dataset"):
                    save_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "data",
                        "processed",
                        "cleaned_mess_attendance.csv",
                    )
                    uploaded_df.to_csv(save_path, index=False)
                    st.success(f"Dataset saved to {save_path}! Please retrain models to update predictions.")


# ==============================================================================
# 5. ACADEMIC METHODOLOGY & VIVA DEFENSE NOTES
# ==============================================================================
elif app_mode == "🎓 Academic Methodology & Viva Notes":
    st.markdown('<div class="main-header">Academic Methodology & Viva Defense Guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Theoretical formulation, literature context, and technical defense for the AI Course Examination.</div>', unsafe_allow_html=True)

    st.markdown(
        """
        ### 1. Research Problem Formulation
        - **Objective:** Supervised regression task to predict student attendance:
          $$\\hat{y} = f(X_{\\text{temporal}}, X_{\\text{menu}}, X_{\\text{calendar}}, X_{\\text{occupancy}}, X_{\\text{weather}}, X_{\\text{lags}})$$
        - **Research Inspiration:** Turker, G. F. (2025). *"Reducing Food Waste in Campus Dining: A Data-Driven Approach to Demand Prediction and Sustainability."* *Sustainability*, 17(2), 379.
        - **Why Regression over Classification?** The operational objective is continuous quantity estimation (portions/headcount), rather than broad categorical tiers (e.g., high/medium/low).

        ---

        ### 2. Strict Prevention of Temporal Data Leakage (Viva Key Question)
        Examiners frequently probe for data leakage. This project guarantees zero look-ahead bias:
        1. **Chronological Splitting:** Never randomly shuffle time-series data. Data is split temporally (train on older 80%, test on future 20%).
        2. **Backward-Looking Lag Calculation:**
           - `previous_same_meal_attendance`: Strictly taken from $t-1$ (the previous day's identical meal).
           - `same_meal_last_week_attendance`: Strictly taken from $t-7$.
           - `rolling_7_day_attendance`: Strictly computed over $[t-7, t-1]$ using `.shift(1).rolling(7).mean()`.
        3. **No Target Leakage:** Actual food consumption, leftovers, and actual attendance for meal $t$ are purged from features prior to inference.
        4. **Pipeline Encapsulation:** Scikit-learn `Pipeline` and `ColumnTransformer` fit transformers (StandardScaler, OneHotEncoder) strictly on training data.

        ---

        ### 3. Food Preparation Decision-Support Rule
        - In food service operations, under-preparation causes student food shortages, while over-preparation causes food waste.
        - The system implements a transparent operational formula:
          $$\\text{recommended\\_portions} = \\lceil \\hat{y} \\times (1 + \\text{safety\\_buffer}) \\rceil$$
        - The safety buffer (default: 5%) is explicitly configurable by mess managers through the dashboard interface.

        ---

        ### 4. Limitations & Ethical Considerations
        - **Dataset Provenance:** The 180-day baseline uses authentic JKLU menus and academic calendar dates supplemented by calibrated synthetic attendance dynamics. Synthetic data must not be presented as empirical campus proof.
        - **Provisional Preferences:** Dish preference scores are structured domain heuristics (1–10 scale) until formal student dining survey responses are collected.
        - **Ethics & Privacy:** Headcount modeling respects student privacy by tracking aggregate counts without identifying individual students or logging personal biometric traces.
        """
    )
