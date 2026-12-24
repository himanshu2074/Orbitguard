"""Horizon-aware XGBoost baseline trainer with exact TreeSHAP attribution support."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from backend.app.data.feature_engineering import build_causal_tabular_features
from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.data.validation import build_horizon_dataset
from backend.app.ml.evaluation import (
    compute_regression_metrics,
    compute_residual_histogram,
    compute_risk_band_metrics,
    sample_actual_vs_predicted,
)


DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 5.0,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "tree_method": "hist",
    "seed": 42,
}


def assemble_multihorizon_tabular(
    df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    horizons: Tuple[float, ...] = (2.0, 1.0, 0.5),
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build causal horizon-filtered tabular dataset across H in {2.0, 1.0, 0.5} days."""
    xs, ys = [], []
    feature_names: List[str] = []
    for h in horizons:
        prefix_df, targets, _ = build_horizon_dataset(df, horizon_days=h, require_future_target=True)
        if len(prefix_df) == 0:
            continue
        x_h, y_h, _, feature_names = build_causal_tabular_features(prefix_df, preprocessor, targets)
        xs.append(x_h)
        assert y_h is not None
        ys.append(y_h)
    return np.vstack(xs), np.concatenate(ys), feature_names


def train_xgboost_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    horizons: Tuple[float, ...] = (2.0, 1.0, 0.5),
    num_boost_round: int = 500,
    early_stopping_rounds: int = 35,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[xgb.Booster, Dict[str, Any]]:
    """Train XGBoost regressor on multi-horizon causal event features and evaluate per horizon."""
    cfg = {**DEFAULT_XGB_PARAMS, **(params or {})}

    X_train, y_train, feature_names = assemble_multihorizon_tabular(train_df, preprocessor, horizons)
    X_val, y_val, _ = assemble_multihorizon_tabular(val_df, preprocessor, horizons)

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)

    evals_result: Dict[str, Dict[str, List[float]]] = {}
    booster = xgb.train(
        params=cfg,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        evals_result=evals_result,
        verbose_eval=False,
    )

    # Event-level evaluation separately at each horizon H on val_df
    horizon_results: Dict[str, Any] = {}
    primary_val_preds = None
    primary_val_true = None
    primary_val_uids: List[str] = []

    for h in horizons:
        prefix_val, targets_val, stats_val = build_horizon_dataset(
            val_df, horizon_days=h, require_future_target=True
        )
        X_h, y_h, uids_h, _ = build_causal_tabular_features(prefix_val, preprocessor, targets_val)
        d_h = xgb.DMatrix(X_h, feature_names=feature_names)
        preds_h = np.clip(booster.predict(d_h), -30.0, 0.0)
        assert y_h is not None

        metrics_h = compute_regression_metrics(y_h, preds_h)
        horizon_results[str(h)] = {
            "horizon_days": h,
            "eligibility": stats_val,
            "metrics": metrics_h,
            "risk_bands": compute_risk_band_metrics(y_h, preds_h),
        }
        if abs(h - 2.0) < 1e-6:
            primary_val_preds = preds_h
            primary_val_true = y_h
            primary_val_uids = uids_h

    # Global feature importance (gain)
    raw_gain = booster.get_score(importance_type="gain")
    top_importance = sorted(
        [{"feature": k, "importance": round(float(v), 4)} for k, v in raw_gain.items()],
        key=lambda d: d["importance"],
        reverse=True,
    )[:20]

    train_loss_curve = evals_result["train"]["rmse"]
    val_loss_curve = evals_result["val"]["rmse"]

    report: Dict[str, Any] = {
        "hyperparameters": cfg,
        "best_iteration": int(booster.best_iteration),
        "tabular_feature_names": feature_names,
        "loss_history": {
            "metric": "RMSE",
            "epochs": list(range(1, len(train_loss_curve) + 1)),
            "train_loss": [round(float(x), 5) for x in train_loss_curve],
            "val_loss": [round(float(x), 5) for x in val_loss_curve],
        },
        "horizon_metrics": horizon_results,
        "primary_horizon_days": 2.0,
        "primary_metrics": horizon_results["2.0"]["metrics"],
        "risk_bands_h2": horizon_results["2.0"]["risk_bands"],
        "residuals_h2": (
            compute_residual_histogram(primary_val_true, primary_val_preds)
            if primary_val_true is not None and primary_val_preds is not None
            else []
        ),
        "actual_vs_predicted_h2": (
            sample_actual_vs_predicted(primary_val_uids, primary_val_true, primary_val_preds)
            if primary_val_true is not None and primary_val_preds is not None
            else []
        ),
        "top_feature_importance": top_importance,
    }
    return booster, report


def save_xgboost_weights(booster: xgb.Booster, bundle_dir: Path) -> None:
    booster.save_model(str(bundle_dir / "model.json"))
