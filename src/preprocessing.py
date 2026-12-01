"""
preprocessing.py
================
Leakage-safe preprocessing pipelines, scikit-learn ColumnTransformer configurations,
and chronological train/test splitting.
"""

from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.feature_engineering import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    ALL_FEATURE_COLUMNS,
    TARGET_FEATURE,
    OPERATIONAL_FEATURES,
    extract_features,
)


def create_preprocessor(
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """
    Creates a scikit-learn ColumnTransformer that scales numerical variables
    and encodes categorical variables, with robust imputers for missing data.

    Categoricals are encoded with `handle_unknown='ignore'` to safely handle unseen dishes
    or events in production.
    """
    num_cols = numerical_cols or NUMERICAL_FEATURES
    cat_cols = categorical_cols or CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",  # Drops any target, operational, or unregistered metadata columns
    )

    return preprocessor


def chronological_train_test_split(
    df: pd.DataFrame, test_ratio: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """
    Splits the dataset strictly chronologically (time-based split).
    The older observations are placed in the training set and the newest
    observations form the test set.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing temporal records.
    test_ratio : float
        Proportion of newest records to reserve for testing (default: 0.20).

    Returns
    -------
    X_train, X_test, y_train, y_test, split_date
    """
    # Extract temporal lags if missing
    df_feat = extract_features(df)

    # Verify target exists
    if TARGET_FEATURE not in df_feat.columns:
        raise ValueError(f"Target column '{TARGET_FEATURE}' not found in dataset.")

    # Explicitly ensure operational and target columns are purged from feature space
    leakage_cols = [TARGET_FEATURE] + OPERATIONAL_FEATURES + ["is_synthetic", "menu_items"]
    feature_cols = [c for c in df_feat.columns if c not in leakage_cols]

    # Chronological cutoff point
    n_total = len(df_feat)
    n_train = int(n_total * (1.0 - test_ratio))

    train_df = df_feat.iloc[:n_train].copy()
    test_df = df_feat.iloc[n_train:].copy()

    split_date = test_df["date"].iloc[0] if "date" in test_df.columns else f"Row {n_train}"

    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_FEATURE].astype(float)

    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_FEATURE].astype(float)

    return X_train, X_test, y_train, y_test, str(split_date)
