"""Unit tests for data loading, schema validation, causal horizon filtering, and safe preprocessing."""

import numpy as np
import pandas as pd
import pytest

from backend.app.data.feature_engineering import build_causal_tabular_features
from backend.app.data.loader import make_event_uid
from backend.app.data.preprocessing import ESAPreprocessor, signed_log1p
from backend.app.data.schema import EXCLUDED_COLUMNS
from backend.app.data.sequence_builder import build_event_sequences
from backend.app.data.validation import (
    assert_no_event_overlap,
    build_horizon_dataset,
    split_events_stratified,
    validate_dataset_schema,
)


def _make_synthetic_esa_df() -> pd.DataFrame:
    rows = []
    # Event 0: multi-obs spanning H=2.0 (unordered input rows to verify sorting)
    e0_tcas = [0.4, 3.8, 1.5, 5.2]
    e0_risks = [-5.2, -12.0, -7.1, -14.0]
    for i, (tca, r) in enumerate(zip(e0_tcas, e0_risks)):
        rows.append(
            {
                "event_id": 0,
                "time_to_tca": tca,
                "mission_id": 1,
                "risk": r,
                "max_risk_estimate": r + 1.0,
                "max_risk_scaling": 3.0,
                "miss_distance": 500.0 + i * 100.0,
                "relative_speed": 14000.0,
                "c_object_type": "DEBRIS",
                "c_position_covariance_det": -8.17e18 if i == 0 else (0.0 if i == 1 else 1e12),
                "t_position_covariance_det": 1e10,
                "mahalanobis_distance": 12.4,
                "t_sigma_r": 25.0,
                "c_sigma_r": 120.0,
                "t_sigma_t": 150.0,
                "c_sigma_t": 800.0,
                "t_sigma_n": 10.0,
                "c_sigma_n": 40.0,
                "c_rcs_estimate": np.nan if i % 2 == 0 else 0.25,
                "F10": np.nan if i == 0 else 72.0,
            }
        )

    # Event 1: single observation (only at 4.0d -> NOT eligible for horizon < 2.0 future target)
    rows.append(
        {
            "event_id": 1,
            "time_to_tca": 4.0,
            "mission_id": 2,
            "risk": -30.0,
            "max_risk_estimate": -10.0,
            "max_risk_scaling": 12.0,
            "miss_distance": 15000.0,
            "relative_speed": 11000.0,
            "c_object_type": "PAYLOAD",
            "c_position_covariance_det": 1e15,
            "t_position_covariance_det": 1e11,
            "mahalanobis_distance": 120.0,
            "t_sigma_r": 20.0,
            "c_sigma_r": 90.0,
            "t_sigma_t": 110.0,
            "c_sigma_t": 500.0,
            "t_sigma_n": 12.0,
            "c_sigma_n": 30.0,
            "c_rcs_estimate": 1.1,
            "F10": 75.0,
        }
    )

    # Event 2: spanning H=2.0 and H=1.0
    for tca, r in [(5.0, -30.0), (2.5, -20.0), (0.8, -30.0)]:
        rows.append(
            {
                "event_id": 2,
                "time_to_tca": tca,
                "mission_id": 3,
                "risk": r,
                "max_risk_estimate": -9.0,
                "max_risk_scaling": 5.0,
                "miss_distance": 9000.0,
                "relative_speed": 9800.0,
                "c_object_type": "UNKNOWN",
                "c_position_covariance_det": 0.0,
                "t_position_covariance_det": 500.0,
                "mahalanobis_distance": 45.0,
                "t_sigma_r": 18.0,
                "c_sigma_r": 70.0,
                "t_sigma_t": 120.0,
                "c_sigma_t": 400.0,
                "t_sigma_n": 8.0,
                "c_sigma_n": 25.0,
                "c_rcs_estimate": np.nan,
                "F10": 70.0,
            }
        )

    df = pd.DataFrame(rows)
    df["partition"] = "train"
    df["raw_event_id"] = df["event_id"]
    df["event_uid"] = [make_event_uid("train", eid) for eid in df["event_id"]]
    df = df.sort_values(by=["raw_event_id", "time_to_tca"], ascending=[True, False]).reset_index(drop=True)
    return df


def test_signed_log1p_handles_zero_negative_and_nan():
    arr = np.array([-8.17e18, 0.0, 1e12, np.nan])
    out = signed_log1p(arr)
    assert out[0] < 0.0 and np.isfinite(out[0])
    assert out[1] == 0.0
    assert out[2] > 0.0 and np.isfinite(out[2])
    assert np.isnan(out[3])


def test_schema_and_leakage_exclusion():
    df = _make_synthetic_esa_df()
    cols = validate_dataset_schema(df)
    for forbidden in EXCLUDED_COLUMNS:
        assert forbidden not in cols


def test_horizon_eligibility_excludes_events_without_future_target():
    df = _make_synthetic_esa_df()
    prefix_df, targets, stats = build_horizon_dataset(df, horizon_days=2.0, require_future_target=True)

    # Only train_0 and train_2 span both >=2.0 and <2.0; train_1 has only 4.0
    assert sorted(targets.keys()) == ["train_0", "train_2"]
    assert stats["dropped_no_future"] == 1
    assert (prefix_df["time_to_tca"] >= 2.0).all()
    assert targets["train_0"] == pytest.approx(-5.2)
    assert targets["train_2"] == pytest.approx(-30.0)


def test_preprocessor_training_fit_only_and_sequence_builder():
    df = _make_synthetic_esa_df()
    prep = ESAPreprocessor().fit(df)
    mat = prep.transform(df)
    assert np.all(np.isfinite(mat))

    # Verify single-observation event sequence builds cleanly without error
    seq = build_event_sequences(df[df["event_uid"] == "train_1"], prep, targets={"train_1": -30.0}, max_seq_len=8)
    assert seq.features.shape[0] == 1
    assert seq.lengths[0] == 1
    assert bool(seq.valid_mask[0, 0]) is True
    assert bool(seq.valid_mask[0, 1]) is False

    # Tabular features build cleanly
    x_tab, y_tab, uids, names = build_causal_tabular_features(df[df["event_uid"] == "train_0"], prep, {"train_0": -5.2})
    assert x_tab.shape == (1, len(names))
    assert y_tab is not None and y_tab[0] == pytest.approx(-5.2)
    assert uids == ["train_0"]


def test_event_stratified_split_has_zero_overlap():
    targets = {f"train_{i}": (-30.0 if i % 3 == 0 else (-12.0 if i % 3 == 1 else -4.5)) for i in range(60)}
    tr, va = split_events_stratified(targets, val_fraction=0.2, seed=42)
    assert_no_event_overlap(tr, va)
    assert len(tr) + len(va) == 60
