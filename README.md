# AI-Based Mess Food Demand Prediction System for Efficient Campus Food Resource Management
### JK Lakshmipat University (JKLU), Jaipur — Odd Semester 2026–27

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-1182C5)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/Project-Academic%20Coursework-success)

---

## 1. Project Overview

University dining halls prepare large quantities of food every day for a fluctuating student population. Attendance varies based on:
- **Menu composition and dish popularity** (e.g., Paneer, Chole Bhature, Dosa vs. basic staples)
- **Day of the week** (e.g., Sunday morning sleep-ins vs. weekday classes)
- **Hostel residential occupancy** (e.g., semester teaching days vs. Diwali/Winter breaks)
- **Academic milestones** (Mid-Term exams, End-Term exams, Sabrang cultural fest, holidays)
- **Weather conditions** (monsoon rainfall, temperature changes in Jaipur)
- **Past attendance momentum** (yesterday's turnout, same-day last week, 7-day rolling trends)

**The Operational Dilemma:**
- **Over-preparation** causes direct food wastage, economic loss, and environmental carbon cost.
- **Under-preparation** causes student food shortages, disruption, and campus dissatisfaction.

**The Solution:**
A machine learning regression system that predicts student meal attendance (`actual_attendance`) and translates predictions into a transparent, buffered food preparation recommendation:
$$\text{recommended\_portions} = \lceil \hat{y} \times (1 + \text{safety\_buffer}) \rceil$$

---

## 2. Research Background & Academic Context

This project draws inspiration from recent literature in campus sustainability and dining analytics:
> **Turker, G. F. (2025).** *"Reducing Food Waste in Campus Dining: A Data-Driven Approach to Demand Prediction and Sustainability."* *Sustainability*, 17(2), 379.  
> DOI: [10.3390/su17020379](https://doi.org/10.3390/su17020379)

### Key Academic Formulation:
- **Task:** Supervised Multivariate Regression
- **Why Regression over Classification?** Mess operations require exact headcounts and portion quantities for kitchen preparation, not coarse tiers (e.g., "high / medium / low").
- **Target Variable:** `actual_attendance` (integer student headcount per meal event).

---

## 3. Project Directory Architecture

```
MESS FOOD PREDICTION/
├── data/
│   ├── raw/                                  # Official PDFs (Academic Calendar & Signed Menus)
│   │   ├── Academic and Activity Calendar...pdf
│   │   ├── MESS_MENU 05-11_Signed.pdf
│   │   ├── MESS MENU 28 Sept-4 Oct.pdf
│   │   └── Mess Menu 21-27 September.pdf
│   ├── processed/                            # Standardized, validated CSVs
│   │   └── cleaned_mess_attendance.csv
│   ├── synthetic/                            # 180-day calibrated dataset (~720 meals)
│   │   └── mess_attendance_dataset.csv
│   └── README.md                             # Data provenance & schema dictionary
├── models/
│   ├── best_model.joblib                     # Serialized winning pipeline (Lasso Regression)
│   ├── all_candidate_models.joblib           # Serialized candidates for interactive switching
│   ├── model_comparison.csv                 # Benchmark metrics across all models
│   ├── feature_importance.csv               # Top coefficients / feature importances
│   ├── test_predictions.csv                 # Held-out predictions vs ground truth
│   └── training_metadata.json                # Pipeline metadata
├── notebooks/
│   ├── exploratory_data_analysis.py          # Standalone EDA & plot generation
│   ├── exploratory_data_analysis.ipynb       # Jupyter Notebook for course reports
│   └── plots/                                # Saved visualization figures
├── src/
│   ├── data_loading.py                       # Ingestion & date standardization
│   ├── data_validation.py                    # Schema compliance & physical boundary checks
│   ├── synthetic_generator.py                # 180-day calendar-grounded generator
│   ├── feature_engineering.py                # Zero-leakage temporal lag calculations
│   ├── preprocessing.py                      # ColumnTransformer & chronological split
│   ├── train.py                              # Model training, comparison & persistence
│   ├── evaluate.py                           # MAE, RMSE, R2, MAPE, residual diagnostics
│   └── predict.py                            # Inference & portion recommendation logic
├── tests/
│   └── test_pipeline.py                      # Unit tests (validation, leakage, formula, models)
├── app.py                                    # Interactive Streamlit Web Application
├── automate_forecast.py                      # Next-day automated forecasting script
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Version control exclusions
└── README.md                                 # Full documentation & viva guide
```

---

## 4. Dataset Design & Provenance

The dataset comprises **1 row per meal event** across four meal slots:
1. **Breakfast:** 08:00 – 09:00
2. **Lunch:** 12:00 – 14:00
3. **High Tea:** 17:00 – 18:00
4. **Dinner:** 20:00 – 22:00

### Feature Categorization:

| Category | Columns | Purpose |
|---|---|---|
| **1. Historical (Lags)** | `previous_same_meal_attendance`, `same_meal_last_week_attendance`, `rolling_7_day_attendance` | Captures recent attendance momentum strictly backwards |
| **2. Menu & Dish** | `main_dish`, `meal_preference_score` (1.0–10.0 provisional) | Dish popularity impact on student turnout |
| **3. Academic & Events** | `is_weekend`, `is_holiday`, `is_exam_period`, `is_campus_event`, `campus_event_type`, `class_activity_level` | Exam attendance spikes, festival drops, fest surges |
| **4. Residency** | `hostel_occupancy` | Upper capacity limit of students living on campus |
| **5. Weather** | `average_temperature_c`, `rainfall_mm` | Jaipur climate effects (monsoon showers, winter chill) |
| **6. Temporal** | `meal_type`, `day_of_week`, `month` | Intra-day and weekly consumption baselines |
| **7. Target & Operational** | `actual_attendance` (Target), `food_prepared_portions`, `leftover_portions` | Ground truth and operational outcomes (purged from inputs) |

### Real vs Synthetic Data Attribution:
- **Real JKLU Sources:** 
  - Official Odd Semester 2026–27 Academic Calendar (exams, Sabrang fest, vacations).
  - 3 weeks of official signed mess menus (21 Sept – 11 Oct 2026, 84 meals).
- **Synthetic Extensions:** 
  - Remaining dates up to 180 days (~720 meals) use calibrated menu rotations matching the JKLU style, tagged explicitly with `menu_source='synthetic_extension'` and `is_synthetic=True`.
  - Student preferences are explicitly documented as **provisional baseline scores**, not measured survey data.

---

## 5. Strict Prevention of Temporal Data Leakage

Data leakage is the most critical technical pitfall in dining demand modeling. This system implements **four structural safeguards**:

```
Chronological Timeline (180 Days):
[================== 80% Training Set (576 meals) ==================] [=== 20% Test Set (144 meals) ===]
July 27, 2026 -----------------------------------------> Dec 18, 2026 --------------------> Jan 22, 2027
```

1. **Chronological Splitting:** Never randomly shuffle time-series data. The model trains strictly on the first 80% (July 27 to Dec 18, 2026) and evaluates on the newest 20% (Dec 18, 2026 to Jan 22, 2027).
2. **Backward-Looking Lags:**
   - $\text{Lag}_1$ uses the previous day's identical meal ($t-1$).
   - $\text{Lag}_7$ uses the same day last week ($t-7$).
   - Rolling 7-day average uses `.shift(1).rolling(7).mean()`, excluding the current observation.
3. **Target & Outcome Exclusion:** `actual_attendance`, `food_prepared_portions`, and `leftover_portions` for meal $t$ are strictly forbidden from entering feature vector $X_t$.
4. **Pipeline Encapsulation:** `StandardScaler` and `OneHotEncoder` are fitted **only on the training split** via scikit-learn `Pipeline([('preprocessor', ...), ('model', ...)])`.

---

## 6. Machine Learning Model Comparison

Models were evaluated on the held-out chronological test set (144 meals).

| Model | MAE | RMSE | $R^2$ | MAPE (%) | Remarks |
|---|---|---|---|---|---|
| **Lasso Regression (Selected)** | **33.13** | **40.17** | **0.9412** | **68.61%** | Best overall generalization; handles multicollinearity via L1 shrinkage |
| **Linear Regression** | 34.68 | 43.33 | 0.9316 | 79.01% | Strong linear baseline, close second |
| **XGBoost Regressor** | 37.01 | 46.25 | 0.9221 | 87.41% | Excellent non-linear capturing of fest/rain interactions |
| **Decision Tree** | 25.46 | 49.36 | 0.9112 | 34.74% | Lowest MAE, but higher variance on outliers |
| **Random Forest** | 43.81 | 54.09 | 0.8934 | 109.13% | Robust ensemble, slight underfitting on vacation extremes |
| **Historical-Average Baseline** | 192.50 | 245.55 | -1.1964 | 480.81% | Fails completely during Winter Vacation when occupancy drops |

### Key Viva Insight:
*Why does the Historical Baseline produce a negative $R^2$ (-1.1964)?*  
Because the chronological test set includes the late December Winter Vacation where occupancy dropped to ~50-80 students. The naive historical average blindly predicts the semester average (~300+ students), yielding errors worse than a horizontal mean. In contrast, the ML models observe `hostel_occupancy`, `is_holiday`, and lagged signals, accurately tracking the vacation drop and achieving $R^2 > 0.94$.

---

## 7. Food Preparation Decision-Support Rule

Predicted attendance is translated into kitchen preparation portions using a transparent, safety-buffered rule:

$$\text{recommended\_portions} = \lceil \text{predicted\_attendance} \times (1 + \text{safety\_buffer}) \rceil$$

### Example:
- **Predicted Attendance:** 320 students
- **Configurable Safety Buffer:** 5% ($0.05$)
- **Buffer Portions:** $\lceil 320 \times 0.05 \rceil = 16$ portions
- **Recommended Preparation:** $320 + 16 = \mathbf{336\text{ portions}}$

The buffer is dynamically adjustable in the Streamlit dashboard (0% to 20%) to adapt to high-stakes dining occasions (e.g., fests, guest visits).

---

## 8. Installation & Execution Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Data Ingestion & Pipeline Initialization
```bash
# Load, validate, and standardize dataset
python -m src.data_loading
```

### Step 3: Train & Benchmark ML Models
```bash
# Trains 6 models, performs chronological split, exports best_model.joblib
python -m src.train
```

### Step 4: Run CLI Inference
```bash
python -m src.predict --meal "Dinner" --dish "Paneer Toofani" --occupancy 510 --buffer 0.05
```

### Step 5: Run Automated Next-Day Forecast
```bash
python automate_forecast.py
```

### Step 6: Run Unit Test Suite
```bash
python -m pytest tests/
```

### Step 7: Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 9. Dashboard Features (`app.py`)

The Streamlit dashboard includes 5 comprehensive modules:
1. **📊 Mess Demand Dashboard:** Visualizes campus headcount trends, boxplots across 4 meal slots, top dinner dishes by turnout, and day-of-week consumption patterns. Prominently displays the **Synthetic vs Real Data Attribution Badge**.
2. **🔮 Meal Attendance Prediction:** Interactive form with live date-picker, dish dropdown, contextual sliders (occupancy, weather, exam flags), and real-time computation of predicted attendance, safety buffer portions, and recommended preparation quantity.
3. **📈 Model Benchmarking & Evaluation:** Comprehensive model comparison table (MAE, RMSE, $R^2$, MAPE), interactive actual-versus-predicted tracking, error/residual distribution, and feature importance rankings.
4. **📁 Data Management & Validation:** Data audit tab detailing schema compliance, missing values, duplicates, and physical boundary checks, plus a file uploader to ingest new CSV exports.
5. **🎓 Academic Methodology & Viva Notes:** Complete theoretical formulation, data leakage defenses, literature citations, and viva defense cheat-sheet embedded directly in the app.

---

## 10. How to Ingest Real Campus Attendance Data

When physical turnstile/RFID mess records or student survey ratings become available:
1. Prepare a CSV file matching the schema in `data/README.md`.
2. Open the **Data Management & Validation** tab in the Streamlit app, or run:
   ```bash
   python -m src.data_loading --input path/to/your/actual_attendance.csv
   ```
3. Retrain the model pipeline:
   ```bash
   python -m src.train
   ```

---

## 11. Viva Defense Quick Reference (Cheat-Sheet)

| Question | Recommended Answer |
|---|---|
| **Q1: Why did you choose regression over classification?** | Kitchen staff require actionable numerical portions (e.g., 340 meals) rather than coarse categories ("Medium demand"). Under-preparation leaves students hungry, while over-preparation creates quantifiable physical food waste. |
| **Q2: How did you ensure your model does not suffer from data leakage?** | We enforced four layers: (1) strictly chronological train/test split (no random shuffling), (2) backward-looking lags only ($t-1$, $t-7$, rolling 7-day with `shift(1)`), (3) zero target features in $X$, and (4) sklearn `Pipeline` where feature scaling is fitted solely on the training partition. |
| **Q3: Why did Lasso Regression perform so well?** | Dining demand features (occupancy, meal slot, dish rating, lagged turnout) have mild collinearity. Lasso’s $L_1$ regularization performs implicit feature selection by zeroing out redundant weights, leading to superior generalization on held-out test data. |
| **Q4: What is the purpose of the safety buffer?** | Predictions inherently carry residual uncertainty ($\approx \pm 30$ students). Applying a configurable buffer ($5\%$) ensures the mess prepares a controlled safety margin, prioritizing hunger prevention while still curbing over-preparation. |
| **Q5: Can you claim this system currently reduced JKLU food waste by 20%?** | No. That would be academically dishonest because the evaluation is conducted on calibrated synthetic semester data with authentic menus. Real reduction claims require deploying the model alongside empirical pre- and post-deployment waste bin weigh-ins. |

---

## 12. Authors & Acknowledgments

- **Institution:** JK Lakshmipat University (JKLU), Jaipur
- **Department:** Computer Science & Engineering / Artificial Intelligence
- **Literature Base:** Turker, G. F. (2025). *Sustainability*, 17(2), 379.
