"""
exploratory_data_analysis.py
============================
Exploratory Data Analysis script for the JKLU Mess Food Demand Prediction System.
Demonstrates attendance distributions, calendar impacts, dish preferences,
and autocorrelation checks for course reports and viva presentations.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loading import load_dataset, get_default_dataset_path


def run_eda(save_plots=True):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plots_dir = os.path.join(base_dir, "notebooks", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    data_path = get_default_dataset_path()
    df, report = load_dataset(data_path)
    df["date"] = pd.to_datetime(df["date"])

    print("=" * 60)
    print("JKLU MESS FOOD DEMAND - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"Total Records: {len(df)}")
    print(f"Date Range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"Meal slots: {df['meal_type'].unique().tolist()}")
    print("\nSummary Statistics of Core Numerical Variables:")
    print(df[["actual_attendance", "hostel_occupancy", "meal_preference_score", "rolling_7_day_attendance"]].describe().round(2))

    # 1. Meal Slot Distributions
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(
        data=df,
        x="meal_type",
        y="actual_attendance",
        hue="meal_type",
        legend=False,
        palette="Set2",
        order=["Breakfast", "Lunch", "High Tea", "Dinner"],
    )
    plt.title("Attendance Distribution by Meal Slot (JKLU Mess)")
    plt.ylabel("Student Headcount")
    plt.xlabel("")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(plots_dir, "01_meal_attendance_distribution.png"), dpi=200)
    plt.close()

    # 2. Time Series: Daily Attendance vs Residency
    daily = df.groupby("date").agg({
        "actual_attendance": "sum",
        "hostel_occupancy": "mean",
    }).reset_index()

    plt.figure(figsize=(11, 4.5))
    plt.plot(daily["date"], daily["actual_attendance"], label="Total Daily Mess Turnout", color="#2563EB", lw=2)
    plt.plot(daily["date"], daily["hostel_occupancy"], label="Hostel Residential Occupancy", color="#64748B", ls="--", alpha=0.7)
    plt.title("Daily Mess Demand vs Campus Hostel Occupancy (Odd Semester 2026-27)")
    plt.ylabel("Students")
    plt.xlabel("Date")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(plots_dir, "02_time_series_turnout_occupancy.png"), dpi=200)
    plt.close()

    # 3. Correlation Matrix (Verification of Lagged Predictive Power)
    corr_cols = [
        "actual_attendance",
        "hostel_occupancy",
        "meal_preference_score",
        "previous_same_meal_attendance",
        "same_meal_last_week_attendance",
        "rolling_7_day_attendance",
        "is_weekend",
        "is_exam_period",
    ]
    corr_df = df[corr_cols].corr()

    plt.figure(figsize=(8, 6.5))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="Blues", cbar=True, square=True)
    plt.title("Feature Correlation Matrix with Ground-Truth Attendance")
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(plots_dir, "03_feature_correlation_matrix.png"), dpi=200)
    plt.close()

    print("\nEDA completed! Plots saved to notebooks/plots/:")
    for f in os.listdir(plots_dir):
        print(f" - notebooks/plots/{f}")


if __name__ == "__main__":
    run_eda()
