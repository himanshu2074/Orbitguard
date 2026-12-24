"""Unit tests for XGBoost, PyTorch LSTM, PyTorch Transformer, registry versioning, and evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.app.data.loader import make_event_uid
from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.ml.evaluation import compute_regression_metrics
from backend.app.ml.inference import predict_for_event
from backend.app.ml.model_registry import (
    ModelNotTrainedError,
    ModelRegistry,
    SchemaCompatibilityError,
)
from backend.app.ml.train_lstm import save_lstm_weights, train_lstm_model
from backend.app.ml.train_transformer import save_transformer_weights, train_transformer_model
from backend.app.ml.train_xgboost import save_xgboost_weights, train_xgboost_model


def _make_training_frame(n_events: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for eid in range(n_events):
        risk_base = -30.0 if eid % 3 == 0 else float(rng.uniform(-18.0, -3.5))
        tcas = [5.5, 3.2, 2.1, 1.4, 0.7, 0.2]
        for step, tca in enumerate(tcas):
            rows.append(
                {
                    "event_id": eid,
                    "time_to_tca": tca,
                    "mission_id": (eid % 4) + 1,
                    "risk": max(-30.0, min(-1.5, risk_base + rng.normal(0, 0.3))),
                    "max_risk_estimate": -7.5,
                    "max_risk_scaling": 4.0,
                    "miss_distance": float(max(20.0, 20000.0 * np.exp((risk_base + 15.0) * -0.1))),
                    "relative_speed": float(rng.uniform(5000, 15000)),
                    "c_object_type": ["DEBRIS", "UNKNOWN", "PAYLOAD"][eid % 3],
                    "c_position_covariance_det": -1e10 if (eid == 0 and step == 0) else float(rng.uniform(1e6, 1e14)),
                    "t_position_covariance_det": float(rng.uniform(1e6, 1e12)),
                    "mahalanobis_distance": float(rng.uniform(0.5, 200.0)),
                    "t_sigma_r": float(rng.uniform(5.0, 60.0)),
                    "c_sigma_r": float(rng.uniform(10.0, 400.0)),
                    "t_sigma_t": float(rng.uniform(50.0, 500.0)),
                    "c_sigma_t": float(rng.uniform(100.0, 2000.0)),
                    "t_sigma_n": float(rng.uniform(5.0, 30.0)),
                    "c_sigma_n": float(rng.uniform(10.0, 100.0)),
                    "c_rcs_estimate": np.nan if step == 0 else float(rng.uniform(0.01, 2.0)),
                    "F10": float(rng.uniform(68.0, 90.0)),
                }
            )
    df = pd.DataFrame(rows)
    df["partition"] = "train"
    df["raw_event_id"] = df["event_id"]
    df["event_uid"] = [make_event_uid("train", eid) for eid in df["event_id"]]
    return df


def test_untrained_model_raises_explicit_error(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models")
    with pytest.raises(ModelNotTrainedError):
        reg.load_bundle("xgboost")


def test_all_three_models_train_save_load_and_predict(tmp_path: Path):
    df = _make_training_frame(36)
    train_df = df[df["event_id"] < 26].reset_index(drop=True)
    val_df = df[df["event_id"] >= 26].reset_index(drop=True)

    prep = ESAPreprocessor().fit(train_df)
    reg = ModelRegistry(tmp_path / "models")

    # 1. XGBoost
    booster, xgb_rep = train_xgboost_model(
        train_df, val_df, prep, horizons=(2.0, 1.0, 0.5), num_boost_round=15, early_stopping_rounds=5
    )
    reg.save_bundle("xgboost", "v1-test", prep, xgb_rep, lambda d: save_xgboost_weights(booster, d))
    assert xgb_rep["primary_metrics"]["count"] == 10

    # 2. LSTM
    lstm_m, lstm_rep = train_lstm_model(
        train_df, val_df, prep, horizons=(2.0, 1.0, 0.5), hidden_dim=32, num_layers=1, epochs=3, batch_size=16
    )
    reg.save_bundle("lstm", "v1-test", prep, lstm_rep, lambda d: save_lstm_weights(lstm_m, d))
    assert lstm_rep["primary_metrics"]["count"] == 10

    # 3. Transformer
    trf_m, trf_rep = train_transformer_model(
        train_df, val_df, prep, horizons=(2.0, 1.0, 0.5), d_model=32, nhead=4, num_layers=1, dim_feedforward=64, epochs=3, batch_size=16
    )
    reg.save_bundle("transformer", "v1-test", prep, trf_rep, lambda d: save_transformer_weights(trf_m, d))
    assert trf_rep["primary_metrics"]["count"] == 10

    # Inference across all three models
    single_ev = val_df[val_df["event_uid"] == "train_26"].copy()
    for name in ("xgboost", "lstm", "transformer"):
        pred = predict_for_event(single_ev, "train_26", name, reg, horizon_days=2.0)
        assert -30.0 <= pred["predicted_risk"] <= 0.0
        assert pred["model_version"] == "v1-test"
        assert pred["feature_schema_version"] == "esa_cdm_v1"
        assert len(pred["feature_explanations"]) > 0
        assert len(pred["trajectory"]) == 3  # 5.5, 3.2, 2.1 >= 2.0

    # Schema mismatch check
    bad_reg = ModelRegistry(tmp_path / "models", expected_schema_version="esa_cdm_v999")
    with pytest.raises(SchemaCompatibilityError):
        bad_reg.load_bundle("xgboost")


def test_regression_metrics_exact_values():
    m = compute_regression_metrics(np.array([-30.0, -5.0, -10.0]), np.array([-29.0, -4.0, -11.0]))
    assert m["count"] == 3
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(1.0)
