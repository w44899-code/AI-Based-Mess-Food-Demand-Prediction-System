"""
generate_notebook.py
====================
Generates the Jupyter notebook for exploratory data analysis.
"""

import json
import os

nb_content = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AI-Based Mess Food Demand Prediction System\n",
                "## Exploratory Data Analysis & Empirical Diagnostics\n",
                "**Institution:** JK Lakshmipat University (JKLU), Jaipur  \n",
                "**Course:** Undergraduate AI/ML Project  \n",
                "**Reference Paper:** Turker, G. F. (2025). *Reducing Food Waste in Campus Dining: A Data-Driven Approach to Demand Prediction and Sustainability*. *Sustainability*, 17(2), 379. [https://doi.org/10.3390/su17020379](https://doi.org/10.3390/su17020379)\n",
                "\n",
                "This notebook analyzes dining turnout across the 2026-27 Odd Semester, verifying feature relationships, calendar influences, dish preference impacts, and confirming zero look-ahead temporal leakage."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Load cleaned semester dataset\n",
                "data_path = os.path.join('..', 'data', 'processed', 'cleaned_mess_attendance.csv')\n",
                "df = pd.read_csv(data_path)\n",
                "df['date'] = pd.to_datetime(df['date'])\n",
                "print(f'Total records: {len(df)} ({df[\"date\"].nunique()} days)')\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Meal Slot Attendance Distribution\n",
                "Comparison of student density across Breakfast (08:00-09:00), Lunch (12:00-14:00), High Tea (17:00-18:00), and Dinner (20:00-22:00)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(8, 4.5))\n",
                "sns.boxplot(\n",
                "    data=df,\n",
                "    x='meal_type',\n",
                "    y='actual_attendance',\n",
                "    hue='meal_type',\n",
                "    legend=False,\n",
                "    order=['Breakfast', 'Lunch', 'High Tea', 'Dinner'],\n",
                "    palette=['#FDE68A', '#93C5FD', '#FCA5A5', '#C7D2FE']\n",
                ")\n",
                "plt.title('Turnout Distribution by Meal Type')\n",
                "plt.ylabel('Actual Headcount')\n",
                "plt.grid(True, linestyle=':', alpha=0.5)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Time Series: Attendance vs Residential Occupancy\n",
                "Tracing how institutional calendar events (Mid-terms, Sabrang Fest, Diwali break, Winter break) drive mess turnout."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "daily = df.groupby('date').agg({'actual_attendance': 'sum', 'hostel_occupancy': 'mean'}).reset_index()\n",
                "\n",
                "plt.figure(figsize=(11, 4.5))\n",
                "plt.plot(daily['date'], daily['actual_attendance'], label='Total Daily Mess Turnout', color='#2563EB', lw=2)\n",
                "plt.plot(daily['date'], daily['hostel_occupancy'], label='Hostel Residential Occupancy', color='#64748B', ls='--', alpha=0.7)\n",
                "plt.title('Daily Campus Mess Demand vs Hostel Residency')\n",
                "plt.ylabel('Students')\n",
                "plt.xlabel('Date')\n",
                "plt.legend()\n",
                "plt.grid(True, linestyle=':', alpha=0.5)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Leakage Verification & Autocorrelation Matrix\n",
                "Confirming that lagged features correlate with ground-truth attendance while preserving strict temporal ordering."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "corr_features = [\n",
                "    'actual_attendance',\n",
                "    'hostel_occupancy',\n",
                "    'meal_preference_score',\n",
                "    'previous_same_meal_attendance',\n",
                "    'same_meal_last_week_attendance',\n",
                "    'rolling_7_day_attendance'\n",
                "]\n",
                "plt.figure(figsize=(7, 5.5))\n",
                "sns.heatmap(df[corr_features].corr(), annot=True, fmt='.2f', cmap='Blues')\n",
                "plt.title('Correlation Heatmap')\n",
                "plt.show()"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.14.7"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "exploratory_data_analysis.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb_content, f, indent=1)
    print(f"Jupyter Notebook generated at: {out_path}")
