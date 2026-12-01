"""
evaluate.py
===========
Model evaluation metrics, residual diagnostics, feature importance extraction,
and comparison utilities.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes regression evaluation metrics: MAE, RMSE, and R2.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # Mean Absolute Percentage Error (avoid division by 0)
    non_zero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero]))) * 100.0
        if np.any(non_zero)
        else 0.0
    )

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2),
    }


def analyze_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculates residual statistics (errors = y_true - y_pred).
    """
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    return {
        "mean_residual": round(float(np.mean(residuals)), 2),
        "std_residual": round(float(np.std(residuals)), 2),
        "max_overprediction": round(float(abs(min(0, np.min(residuals)))), 2),
        "max_underprediction": round(float(max(0, np.max(residuals))), 2),
    }


def extract_feature_importance(pipeline, feature_names: List[str], top_n: int = 15) -> pd.DataFrame:
    """
    Extracts feature importances (for tree models) or absolute coefficients (for linear models).
    """
    try:
        model = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocessor"]

        # Get transformed feature names
        transformed_names = preprocessor.get_feature_names_out()
        cleaned_names = [
            n.replace("num__", "").replace("cat__", "") for n in transformed_names
        ]

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            metric_col = "Importance"
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_)
            metric_col = "Abs_Coefficient"
        else:
            return pd.DataFrame()

        df_imp = pd.DataFrame(
            {"Feature": cleaned_names, metric_col: importances}
        )
        df_imp = df_imp.sort_values(by=metric_col, ascending=False).head(top_n).reset_index(drop=True)
        return df_imp
    except Exception:
        return pd.DataFrame()
