"""Event-level evaluation metrics across horizons, risk regimes, and residual distributions."""

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute event-level regression metrics and auxiliary high-risk ranking metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if len(y_t) == 0:
        return {"count": 0, "mae": None, "rmse": None, "r2": None}

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if np.var(y_t) > 1e-12 else 0.0

    # Auxiliary high-risk detection ranking metrics (prototype threshold >= -6.0 and >= -5.0)
    auroc_m6 = None
    prauc_m6 = None
    labels_m6 = (y_t >= -6.0).astype(int)
    if 0 < np.sum(labels_m6) < len(labels_m6):
        auroc_m6 = float(roc_auc_score(labels_m6, y_p))
        prauc_m6 = float(average_precision_score(labels_m6, y_p))

    auroc_m5 = None
    labels_m5 = (y_t >= -5.0).astype(int)
    if 0 < np.sum(labels_m5) < len(labels_m5):
        auroc_m5 = float(roc_auc_score(labels_m5, y_p))

    return {
        "count": int(len(y_t)),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
        "auroc_ge_m6": round(auroc_m6, 5) if auroc_m6 is not None else None,
        "prauc_ge_m6": round(prauc_m6, 5) if prauc_m6 is not None else None,
        "auroc_ge_m5": round(auroc_m5, 5) if auroc_m5 is not None else None,
    }


def compute_risk_band_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict[str, Any]]:
    """Break down event-level MAE/RMSE across ESA log10 risk regimes."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    bands = [
        ("Floor (-30.0)", y_t <= -29.999),
        ("Low (-30.0, -6.0)", (y_t > -29.999) & (y_t < -6.0)),
        ("Moderate [-6.0, -5.0)", (y_t >= -6.0) & (y_t < -5.0)),
        ("High/Critical (>= -5.0)", y_t >= -5.0),
    ]
    out: List[Dict[str, Any]] = []
    for label, mask in bands:
        n = int(np.sum(mask))
        if n == 0:
            out.append({"band": label, "count": 0, "mae": None, "rmse": None})
        else:
            out.append(
                {
                    "band": label,
                    "count": n,
                    "mae": round(float(mean_absolute_error(y_t[mask], y_p[mask])), 5),
                    "rmse": round(float(root_mean_squared_error(y_t[mask], y_p[mask])), 5),
                }
            )
    return out


def compute_residual_histogram(
    y_true: np.ndarray, y_pred: np.ndarray, bins: int = 24
) -> List[Dict[str, Any]]:
    """Compute residual (y_pred - y_true) histogram bins for frontend visualization."""
    residuals = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    if len(residuals) == 0:
        return []
    clipped = np.clip(residuals, -25.0, 25.0)
    counts, edges = np.histogram(clipped, bins=bins)
    return [
        {
            "bin_start": round(float(edges[i]), 3),
            "bin_end": round(float(edges[i + 1]), 3),
            "bin_center": round(float((edges[i] + edges[i + 1]) / 2.0), 3),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def sample_actual_vs_predicted(
    event_uids: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_points: int = 350,
) -> List[Dict[str, Any]]:
    """Deterministically sample event predictions for scatter plots without payload bloat."""
    n = len(y_true)
    if n == 0:
        return []
    if n <= max_points:
        idxs = np.arange(n)
    else:
        idxs = np.linspace(0, n - 1, max_points, dtype=int)
    return [
        {
            "event_uid": event_uids[i],
            "actual": round(float(y_true[i]), 4),
            "predicted": round(float(y_pred[i]), 4),
            "error": round(float(y_pred[i] - y_true[i]), 4),
        }
        for i in idxs
    ]
