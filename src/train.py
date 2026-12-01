"""
train.py
========
Trains and compares multiple machine learning regression models for university mess
food demand prediction using chronological train/test splitting and leakage-safe pipelines.

Models compared:
1. Historical-Average Baseline (by meal_type & day_of_week)
2. Linear Regression
3. Lasso Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. XGBoost Regressor
"""

import os
import json
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from src.data_loading import load_dataset, get_default_dataset_path
from src.preprocessing import create_preprocessor, chronological_train_test_split
from src.evaluate import calculate_metrics, analyze_residuals, extract_feature_importance


class HistoricalAverageBaseline(BaseEstimator, RegressorMixin):
    """
    Heuristic baseline model that predicts the historical average attendance
    stratified by (meal_type, day_of_week) from the training set.
    """
    def __init__(self):
        self.lookup_ = {}
        self.meal_lookup_ = {}
        self.global_mean_ = 300.0

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = X.copy()
        df["_target"] = y.values

        self.global_mean_ = float(df["_target"].mean())
        if "meal_type" in df.columns and "day_of_week" in df.columns:
            grouped = df.groupby(["meal_type", "day_of_week"])["_target"].mean()
            self.lookup_ = grouped.to_dict()

        if "meal_type" in df.columns:
            self.meal_lookup_ = df.groupby("meal_type")["_target"].mean().to_dict()

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in X.iterrows():
            meal = row.get("meal_type", None)
            dow = row.get("day_of_week", None)
            key = (meal, dow)

            if key in self.lookup_:
                preds.append(self.lookup_[key])
            elif meal in self.meal_lookup_:
                preds.append(self.meal_lookup_[meal])
            else:
                preds.append(self.global_mean_)
        return np.array(preds)


def build_candidate_models():
    """Returns a dictionary of candidate models to evaluate."""
    models = {
        "Historical-Average Baseline": HistoricalAverageBaseline(),
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=0.8, max_iter=3000, random_state=42),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=10, min_samples_split=4, random_state=42),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=0,
        )
    return models


def train_and_evaluate(dataset_path: str = None, models_dir: str = None):
    """
    Executes end-to-end model training, chronological evaluation, model comparison,
    and artifact persistence.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = dataset_path or get_default_dataset_path()
    out_dir = models_dir or os.path.join(base_dir, "models")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading data from: {data_path}")
    df, report = load_dataset(data_path)

    print(f"Chronologically splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test, split_date = chronological_train_test_split(df, test_ratio=0.20)
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Chronological split date: {split_date}")

    candidate_models = build_candidate_models()
    comparison_results = []
    trained_pipelines = {}
    test_predictions_df = pd.DataFrame({
        "date": X_test["date"] if "date" in X_test.columns else range(len(X_test)),
        "meal_type": X_test["meal_type"] if "meal_type" in X_test.columns else "Meal",
        "day_of_week": X_test["day_of_week"] if "day_of_week" in X_test.columns else "Day",
        "actual_attendance": y_test.values,
    })

    for name, model in candidate_models.items():
        print(f"\nTraining: {name}...")
        if name == "Historical-Average Baseline":
            # Baseline directly consumes data without column transformation
            pipeline = Pipeline(steps=[("model", model)])
            pipeline.fit(X_train, y_train)
        else:
            preprocessor = create_preprocessor()
            pipeline = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ])
            pipeline.fit(X_train, y_train)

        # Predict on test set
        y_pred = pipeline.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        residuals = analyze_residuals(y_test, y_pred)

        print(f"  -> MAE: {metrics['MAE']} | RMSE: {metrics['RMSE']} | R2: {metrics['R2']} | MAPE: {metrics['MAPE']}%")

        entry = {
            "Model": name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "MAPE (%)": metrics["MAPE"],
            "Std Residual": residuals["std_residual"],
            "Max Underpred": residuals["max_underprediction"],
            "Max Overpred": residuals["max_overprediction"],
        }
        comparison_results.append(entry)
        trained_pipelines[name] = pipeline
        test_predictions_df[f"pred_{name}"] = np.round(y_pred, 1)

    # Convert to DataFrame and sort by lowest RMSE
    comparison_df = pd.DataFrame(comparison_results).sort_values(by="RMSE").reset_index(drop=True)
    best_model_name = comparison_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    print("\n" + "=" * 65)
    print("MODEL COMPARISON SUMMARY (CHRONOLOGICAL TEST SET)")
    print("=" * 65)
    print(comparison_df.to_string(index=False))
    print("=" * 65)
    print(f"Selected Best Model: {best_model_name}")

    # Save artifacts
    best_model_path = os.path.join(out_dir, "best_model.joblib")
    joblib.dump(best_pipeline, best_model_path)
    print(f"Saved best pipeline to: {best_model_path}")

    # Also save dictionary of all candidate pipelines for interactive dashboard switching
    all_models_path = os.path.join(out_dir, "all_candidate_models.joblib")
    joblib.dump(trained_pipelines, all_models_path)

    comparison_path = os.path.join(out_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_path, index=False)

    metadata_path = os.path.join(out_dir, "training_metadata.json")
    metadata = {
        "best_model": best_model_name,
        "dataset_path": data_path,
        "total_records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "split_date": split_date,
        "metrics": comparison_df.iloc[0].to_dict(),
        "is_synthetic_dataset": bool(df["is_synthetic"].iloc[0]) if "is_synthetic" in df.columns else False,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    test_preds_path = os.path.join(out_dir, "test_predictions.csv")
    test_predictions_df.to_csv(test_preds_path, index=False)

    # Feature importance extraction for best model
    feat_imp_df = extract_feature_importance(best_pipeline, X_train.columns)
    if not feat_imp_df.empty:
        feat_imp_path = os.path.join(out_dir, "feature_importance.csv")
        feat_imp_df.to_csv(feat_imp_path, index=False)
        print(f"Saved feature importances to: {feat_imp_path}")

    return comparison_df, best_model_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate mess demand prediction models.")
    parser.add_argument("--data", type=str, default=None, help="Path to input dataset CSV.")
    parser.add_argument("--models_dir", type=str, default=None, help="Directory to save trained models.")
    args = parser.parse_args()

    train_and_evaluate(dataset_path=args.data, models_dir=args.models_dir)
