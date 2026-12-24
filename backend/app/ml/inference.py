"""Horizon-aware inference and explainability across XGBoost, LSTM, and Transformer."""

from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from backend.app.data.feature_engineering import build_causal_tabular_features
from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.data.sequence_builder import build_event_sequences
from backend.app.ml.model_registry import ModelRegistry


def classify_risk_band(
    risk_score: float,
    moderate_th: float = -6.0,
    high_th: float = -5.0,
    critical_th: float = -4.0,
) -> str:
    """Categorize raw log10 risk score using configurable prototype thresholds."""
    if risk_score >= critical_th:
        return "Critical"
    if risk_score >= high_th:
        return "High"
    if risk_score >= moderate_th:
        return "Moderate"
    return "Low"


def _top_feature_explanations_xgb(
    booster: xgb.Booster,
    X: np.ndarray,
    feature_names: List[str],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Compute exact TreeSHAP feature contributions via XGBoost pred_contribs."""
    dmat = xgb.DMatrix(X, feature_names=feature_names)
    contribs = booster.predict(dmat, pred_contribs=True)[0][:-1]  # last entry is bias
    order = np.argsort(-np.abs(contribs))[:top_k]
    return [
        {
            "feature": feature_names[int(idx)],
            "attribution": round(float(contribs[int(idx)]), 5),
            "direction": "increases_risk" if contribs[int(idx)] >= 0 else "decreases_risk",
        }
        for idx in order
    ]


def _top_feature_explanations_torch(
    model: torch.nn.Module,
    seq_features: np.ndarray,
    seq_tca: np.ndarray,
    seq_mask: np.ndarray,
    seq_lens: np.ndarray,
    feature_names: List[str],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Compute gradient * input feature saliency averaged across valid timesteps."""
    model.eval()
    x = torch.from_numpy(seq_features.copy()).requires_grad_(True)
    tca = torch.from_numpy(seq_tca)
    mask = torch.from_numpy(seq_mask)
    lens = torch.from_numpy(seq_lens)

    model.zero_grad()
    out = model(x, tca, mask, lens)
    out.sum().backward()
    assert x.grad is not None

    # Sum signed grad * input across valid sequence timesteps
    valid_f = mask.unsqueeze(-1).float()
    sal = (x.grad * x * valid_f).sum(dim=1)[0].detach().numpy()
    order = np.argsort(-np.abs(sal))[:top_k]
    return [
        {
            "feature": feature_names[int(idx)],
            "attribution": round(float(sal[int(idx)]), 5),
            "direction": "increases_risk" if sal[int(idx)] >= 0 else "decreases_risk",
        }
        for idx in order
    ]


def predict_for_event(
    event_df: pd.DataFrame,
    event_uid: str,
    model_name: str,
    registry: ModelRegistry,
    horizon_days: float = 2.0,
    model_version: str | None = None,
    thresholds: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """
    Run causal inference on an event's CDM sequence up to cutoff `horizon_days`.

    - Exposes only CDMs with time_to_tca >= horizon_days when available.
    - If an event has no CDMs >= horizon_days (e.g., an event first detected < 2 days),
      reports `input_availability_status="NO_PREFIX_AT_HORIZON"` clearly unless all CDMs
      prior to final observation are explicitly requested.
    """
    bundle = registry.load_bundle(model_name, model_version=model_version)
    preprocessor: ESAPreprocessor = bundle["preprocessor"]
    meta: Dict[str, Any] = bundle["metadata"]
    model = bundle["model"]

    sorted_df = event_df.sort_values(by="time_to_tca", ascending=False, kind="mergesort").reset_index(
        drop=True
    )
    prefix_df = sorted_df[sorted_df["time_to_tca"] >= horizon_days].copy()

    if prefix_df.empty:
        # Explicit fallback notice: use earliest available CDM without pretending it met horizon H
        availability_status = f"FALLBACK_EARLIEST_CDM (no observations >= {horizon_days}d)"
        prefix_df = sorted_df.iloc[[0]].copy()
    else:
        has_future = bool((sorted_df["time_to_tca"] < horizon_days).any())
        availability_status = (
            f"CAUSAL_PREFIX_WITH_FUTURE_TARGET ({len(prefix_df)} CDMs >= {horizon_days}d)"
            if has_future
            else f"EARLY_PREFIX_ONLY ({len(prefix_df)} CDMs >= {horizon_days}d; no < {horizon_days}d observation in partition)"
        )

    th = thresholds or {"moderate": -6.0, "high": -5.0, "critical": -4.0}
    actual_final_risk = float(sorted_df["risk"].iloc[-1]) if "risk" in sorted_df.columns else None
    is_test_partition = str(event_uid).startswith("test_")

    def _score_slice(slice_df: pd.DataFrame) -> float:
        if model_name == "xgboost":
            tab_names: List[str] = meta["tabular_feature_names"]
            x_s, _, _, _ = build_causal_tabular_features(slice_df, preprocessor, targets=None)
            dmat = xgb.DMatrix(x_s, feature_names=tab_names)
            return float(np.clip(model.predict(dmat)[0], -30.0, 0.0))
        seq = build_event_sequences(
            slice_df,
            preprocessor,
            targets=None,
            max_seq_len=int(meta["hyperparameters"].get("max_seq_len", 24)),
        )
        with torch.no_grad():
            pred = model(
                torch.from_numpy(seq.features),
                torch.from_numpy(seq.time_to_tca),
                torch.from_numpy(seq.valid_mask),
                torch.from_numpy(seq.lengths),
            )
        return float(np.clip(pred.item(), -30.0, 0.0))

    # Main prediction at requested causal prefix
    if model_name == "xgboost":
        tab_names = meta["tabular_feature_names"]
        x_tab, _, _, _ = build_causal_tabular_features(prefix_df, preprocessor, targets=None)
        dmat = xgb.DMatrix(x_tab, feature_names=tab_names)
        predicted_risk = float(np.clip(model.predict(dmat)[0], -30.0, 0.0))
        explanations = _top_feature_explanations_xgb(model, x_tab, tab_names, top_k=10)
        explain_method = "Exact TreeSHAP (XGBoost pred_contribs)"
        explain_note = "Exact Shapley value contributions over causal tabular features at the selected cutoff."
    else:
        max_seq_len = int(meta["hyperparameters"].get("max_seq_len", 24))
        seq = build_event_sequences(prefix_df, preprocessor, targets=None, max_seq_len=max_seq_len)
        with torch.no_grad():
            pred = model(
                torch.from_numpy(seq.features),
                torch.from_numpy(seq.time_to_tca),
                torch.from_numpy(seq.valid_mask),
                torch.from_numpy(seq.lengths),
            )
        predicted_risk = float(np.clip(pred.item(), -30.0, 0.0))
        explanations = _top_feature_explanations_torch(
            model,
            seq.features,
            seq.time_to_tca,
            seq.valid_mask,
            seq.lengths,
            preprocessor.output_feature_names,
            top_k=10,
        )
        explain_method = "Gradient × Input Saliency"
        explain_note = (
            "Local first-order input sensitivity summed across valid CDM timesteps. "
            "Unlike TreeSHAP, gradient saliency is a local linear approximation and does not yield calibrated uncertainty."
        )

    # Sequential prefix trajectory over time (strictly causal prefixes up to cutoff)
    timeline: List[Dict[str, Any]] = []
    for end_idx in range(1, len(prefix_df) + 1):
        sub = prefix_df.iloc[:end_idx]
        tca_val = float(sub["time_to_tca"].iloc[-1])
        obs_risk = float(sub["risk"].iloc[-1]) if "risk" in sub.columns else None
        timeline.append(
            {
                "step": end_idx,
                "time_to_tca": round(tca_val, 4),
                "predicted_final_risk": round(_score_slice(sub), 4),
                "observed_cdm_risk": round(obs_risk, 4) if obs_risk is not None else None,
            }
        )

    pred_error = (
        round(predicted_risk - actual_final_risk, 4)
        if (actual_final_risk is not None and not is_test_partition)
        else None
    )

    return {
        "event_uid": event_uid,
        "partition": "test" if is_test_partition else "train",
        "model_name": model_name,
        "model_version": bundle["model_version"],
        "feature_schema_version": preprocessor.feature_schema_version,
        "horizon_days": horizon_days,
        "predicted_risk": round(predicted_risk, 4),
        "risk_category": classify_risk_band(
            predicted_risk, th["moderate"], th["high"], th["critical"]
        ),
        "actual_final_risk": round(actual_final_risk, 4) if actual_final_risk is not None else None,
        "target_label": (
            "Latest early-horizon CDM risk (>=2.0d; final <2.0d target absent in test_data.csv)"
            if is_test_partition
            else "Final observed ESA CDM risk estimate"
        ),
        "prediction_error": pred_error,
        "input_availability_status": availability_status,
        "cdms_used": int(len(prefix_df)),
        "total_cdms_in_event": int(len(sorted_df)),
        "explainability_method": explain_method,
        "explainability_limitation": explain_note,
        "feature_explanations": explanations,
        "trajectory": timeline,
        "uncertainty_note": (
            "Point regression output (log10 ESA CDM risk estimate); calibrated prediction intervals are not estimated."
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
