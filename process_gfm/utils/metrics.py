"""
Evaluation metrics for predictive process monitoring tasks.

- Next-activity: Accuracy, Macro-F1
- Remaining time: MAE, RMSE, R²
- Risk prediction: AUC, F1, Precision@10%Recall
"""

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    precision_recall_curve,
)


def compute_metrics(
    task: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Compute task-specific metrics.

    Args:
        task: One of 'activity', 'time', 'risk'.
        y_true: Ground truth labels / values.
        y_pred: Predicted labels / values.
        y_prob: Predicted probabilities (for activity and risk tasks).

    Returns:
        Dictionary of metric name → value.
    """
    if task == "activity":
        return _activity_metrics(y_true, y_pred)
    elif task == "time":
        return _time_metrics(y_true, y_pred)
    elif task == "risk":
        return _risk_metrics(y_true, y_pred, y_prob)
    else:
        raise ValueError(f"Unknown task: {task}")


def _activity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Next-activity prediction metrics — Table 4."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def _time_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Remaining-time prediction metrics — Table 5."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0
    return {"mae_days": mae / 24.0, "rmse_days": rmse / 24.0, "r2": r2}


def _risk_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None
) -> Dict[str, float]:
    """Risk prediction metrics — Table 7."""
    results: Dict[str, float] = {}

    # F1
    results["f1"] = f1_score(y_true, y_pred, zero_division=0)

    # AUC (requires probability scores)
    if y_prob is not None and len(np.unique(y_true)) > 1:
        results["auc"] = roc_auc_score(y_true, y_prob)
    else:
        results["auc"] = 0.0

    # Precision @ 10% recall
    if y_prob is not None and len(np.unique(y_true)) > 1:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        # Find precision at the threshold closest to 10% recall
        idx = np.argmin(np.abs(recall - 0.10))
        results["p_at_10_recall"] = float(precision[idx])
    else:
        results["p_at_10_recall"] = 0.0

    return results
