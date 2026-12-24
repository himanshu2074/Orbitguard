"""End-to-end training orchestrator for XGBoost, LSTM, and Transformer with event-level evaluation."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from backend.app.core.config import Settings
from backend.app.data.loader import build_event_index, load_partition_dataframe
from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.data.validation import (
    assert_no_event_overlap,
    build_horizon_dataset,
    split_events_stratified,
)
from backend.app.ml.evaluation import compute_regression_metrics
from backend.app.ml.model_registry import ModelRegistry, make_model_version
from backend.app.ml.train_lstm import save_lstm_weights, train_lstm_model
from backend.app.ml.train_transformer import save_transformer_weights, train_transformer_model
from backend.app.ml.train_xgboost import save_xgboost_weights, train_xgboost_model

logger = logging.getLogger("orbitalguard.ml.pipeline")

HORIZONS = (2.0, 1.0, 0.5)


def run_full_training_pipeline(
    settings: Settings,
    models_to_train: Sequence[str] = ("xgboost", "lstm", "transformer"),
    seed: int = 42,
    epochs: int = 20,
) -> Dict[str, Any]:
    """
    Execute the complete leakage-safe ML training and event-level evaluation pipeline:
      1. Ensure SQLite esa_events index exists.
      2. Load canonical train_data.csv (and test_data.csv for early-horizon check only).
      3. Perform strict event-grouped stratified 80/20 split on train_data.csv events.
      4. Fit ESAPreprocessor strictly on training-split rows (never validation or test).
      5. Train requested models and evaluate event-level forecasts at H in {2.0, 1.0, 0.5} days.
      6. Persist versioned model bundles and evaluation_summary.json.
    """
    build_event_index(
        settings.sqlite_db_path,
        settings.train_csv_path,
        settings.test_csv_path,
        force_rebuild=False,
    )

    logger.info("Loading canonical training dataset from %s", settings.train_csv_path)
    full_train_df = load_partition_dataframe(settings.train_csv_path, "train")

    # Compute final observed risk per training event for stratified event-level split
    event_final_risk = (
        full_train_df.groupby("event_uid", sort=False)["risk"].last().to_dict()
    )
    train_uids, val_uids = split_events_stratified(event_final_risk, val_fraction=0.2, seed=seed)
    assert_no_event_overlap(train_uids, val_uids)

    train_uid_set = set(train_uids)
    val_uid_set = set(val_uids)
    train_split_df = full_train_df[full_train_df["event_uid"].isin(train_uid_set)].reset_index(drop=True)
    val_split_df = full_train_df[full_train_df["event_uid"].isin(val_uid_set)].reset_index(drop=True)

    # Fit preprocessor strictly on training-split rows
    preprocessor = ESAPreprocessor()
    preprocessor.fit(train_split_df)

    registry = ModelRegistry(settings.models_path, expected_schema_version=settings.feature_schema_version)
    version = make_model_version("v1.0.0")

    results_dir = settings.results_path
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "evaluation_summary.json"
    existing_summary: Dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    model_reports: Dict[str, Any] = existing_summary.get("models", {})
    for fam in ("xgboost", "lstm", "transformer"):
        if fam not in model_reports and fam not in models_to_train:
            active_meta = registry.get_active_metadata(fam)
            if active_meta is not None:
                model_reports[fam] = active_meta

    # Naive persistence baseline on val_split_df at H=2.0 for scientific reference
    p2_df, t2_map, stats2 = build_horizon_dataset(val_split_df, horizon_days=2.0, require_future_target=True)
    last_obs_risk = p2_df.groupby("event_uid", sort=False)["risk"].last().to_dict()
    pers_y_true = np.array([t2_map[u] for u in sorted(t2_map.keys())], dtype=np.float64)
    pers_y_pred = np.array([last_obs_risk[u] for u in sorted(t2_map.keys())], dtype=np.float64)
    persistence_baseline_h2 = compute_regression_metrics(pers_y_true, pers_y_pred)

    if "xgboost" in models_to_train:
        logger.info("Training XGBoost baseline...")
        booster, xgb_report = train_xgboost_model(
            train_split_df, val_split_df, preprocessor, horizons=HORIZONS
        )
        registry.save_bundle(
            model_name="xgboost",
            model_version=version,
            preprocessor=preprocessor,
            metadata=xgb_report,
            save_weights_fn=lambda d: save_xgboost_weights(booster, d),
        )
        model_reports["xgboost"] = {**xgb_report, "model_version": version}

    if "lstm" in models_to_train:
        logger.info("Training PyTorch LSTM...")
        lstm_model, lstm_report = train_lstm_model(
            train_split_df,
            val_split_df,
            preprocessor,
            horizons=HORIZONS,
            epochs=epochs,
            seed=seed,
        )
        registry.save_bundle(
            model_name="lstm",
            model_version=version,
            preprocessor=preprocessor,
            metadata=lstm_report,
            save_weights_fn=lambda d: save_lstm_weights(lstm_model, d),
        )
        model_reports["lstm"] = {**lstm_report, "model_version": version}

    if "transformer" in models_to_train:
        logger.info("Training PyTorch Transformer...")
        trf_model, trf_report = train_transformer_model(
            train_split_df,
            val_split_df,
            preprocessor,
            horizons=HORIZONS,
            epochs=epochs,
            seed=seed,
        )
        registry.save_bundle(
            model_name="transformer",
            model_version=version,
            preprocessor=preprocessor,
            metadata=trf_report,
            save_weights_fn=lambda d: save_transformer_weights(trf_model, d),
        )
        model_reports["transformer"] = {**trf_report, "model_version": version}

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feature_schema_version": preprocessor.feature_schema_version,
        "schema_fingerprint": preprocessor.schema_fingerprint,
        "evaluation_protocol": {
            "primary_method": "Event-level evaluation (1 prediction per unique event_id per horizon)",
            "split_strategy": "Stratified event-grouped 80/20 split on train_data.csv (seed=42, zero event overlap)",
            "train_event_count": len(train_uids),
            "val_event_count": len(val_uids),
            "horizons_days": list(HORIZONS),
            "horizon_eligibility_rule": (
                "Events must have >=1 CDM with time_to_tca >= H, >=1 later CDM with time_to_tca < H, "
                "and a finite final observed ESA CDM risk estimate."
            ),
            "test_csv_limitation_note": (
                "test_data.csv contains 0 observations below 2.0 days before TCA (range 2.0002 to 6.9932 days). "
                "Therefore test_data.csv is NOT used as final observed ESA CDM risk estimate ground truth."
            ),
            "val_h2_eligibility": stats2,
            "val_h2_persistence_baseline": persistence_baseline_h2,
        },
        "models": model_reports,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training and evaluation complete. Summary saved to %s", summary_path)
    return summary
