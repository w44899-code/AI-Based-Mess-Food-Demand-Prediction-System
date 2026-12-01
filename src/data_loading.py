"""
data_loading.py
===============
Robust data loading, formatting, and preprocessing ingestion pipeline for mess demand records.
"""

import os
import argparse
from typing import Tuple, Dict, Any
import pandas as pd
from src.data_validation import validate_dataset


def load_dataset(file_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads a dataset from CSV, standardizes column types, parses dates,
    and performs automated data validation.

    Parameters
    ----------
    file_path : str
        Path to CSV file.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned dataframe and validation report dictionary.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    df = pd.read_csv(file_path)

    # Standardize column names (strip whitespace, lowercase)
    df.columns = [c.strip() for c in df.columns]

    # Convert date to standard datetime
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # Fill optional operational columns if absent
    if "food_prepared_portions" not in df.columns:
        df["food_prepared_portions"] = None
    if "leftover_portions" not in df.columns:
        df["leftover_portions"] = None

    # Sort chronologically by date and meal order to ensure correct time-series alignment
    meal_order = {"Breakfast": 0, "Lunch": 1, "High Tea": 2, "Dinner": 3}
    if "date" in df.columns and "meal_type" in df.columns:
        df["_meal_order"] = df["meal_type"].map(meal_order).fillna(99)
        df = df.sort_values(by=["date", "_meal_order"]).reset_index(drop=True)
        df = df.drop(columns=["_meal_order"])

    validation_report = validate_dataset(df)
    return df, validation_report


def get_default_dataset_path() -> str:
    """Returns the primary dataset path (synthetic or processed)."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_path = os.path.join(base_dir, "data", "processed", "cleaned_mess_attendance.csv")
    if os.path.exists(processed_path):
        return processed_path
    synthetic_path = os.path.join(base_dir, "data", "synthetic", "mess_attendance_dataset.csv")
    return synthetic_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and validate mess demand dataset.")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV file. Defaults to synthetic dataset.",
    )
    args = parser.parse_args()

    input_path = args.input or get_default_dataset_path()
    print(f"Loading dataset from: {input_path}")
    df, report = load_dataset(input_path)

    print("\n--- Validation Report ---")
    print(f"Dataset Valid: {report['is_valid']}")
    print(f"Total Rows: {report['row_count']}")
    print(f"Synthetic Records: {report['synthetic_count']} | Real Records: {report['real_count']}")
    if report["warnings"]:
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f" - {w}")
    if report["invalid_values"]:
        print("\nErrors:")
        for e in report["invalid_values"]:
            print(f" - {e}")

    # Save to processed directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(proc_dir, exist_ok=True)
    out_file = os.path.join(proc_dir, "cleaned_mess_attendance.csv")
    df.to_csv(out_file, index=False)
    print(f"\nSaved processed dataset to: {out_file}")
