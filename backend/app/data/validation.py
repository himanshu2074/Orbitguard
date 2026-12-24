"""Schema validation, leakage safeguards, and causal horizon eligibility filtering."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.app.data.schema import (
    CATEGORICAL_COLUMNS,
    EXCLUDED_COLUMNS,
    TARGET_COLUMN,
)

REQUIRED_CORE_COLUMNS = {
    "event_id",
    "time_to_tca",
    "mission_id",
    "risk",
    "miss_distance",
    "relative_speed",
    "c_object_type",
}


def validate_dataset_schema(df: pd.DataFrame) -> List[str]:
    """Validate required columns and return ordered raw feature column names."""
    missing_core = REQUIRED_CORE_COLUMNS - set(df.columns)
    if missing_core:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_core)}")

    # Discover raw model input columns dynamically from schema while excluding leakage/IDs
    internal_meta = {"partition", "raw_event_id", "event_uid"}
    input_columns = [
        c for c in df.columns if c not in EXCLUDED_COLUMNS and c not in internal_meta
    ]
    if TARGET_COLUMN in input_columns:
        raise AssertionError("Target leakage guard triggered: 'risk' found in input features")
    return input_columns


def assert_no_event_overlap(train_uids: List[str], val_uids: List[str]) -> None:
    """Verify strict event-level separation between train and validation partitions."""
    overlap = set(train_uids) & set(val_uids)
    if overlap:
        raise AssertionError(
            f"Event leakage detected: {len(overlap)} events shared between train and validation"
        )


def build_horizon_dataset(
    df: pd.DataFrame,
    horizon_days: float,
    require_future_target: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, int]]:
    """
    Filter events and observations causally for a prediction horizon H (days before TCA).

    Explicit Horizon Eligibility (when require_future_target=True):
      1. At least one CDM with time_to_tca >= horizon_days (causal input prefix),
      2. At least one later CDM with time_to_tca < horizon_days, AND
      3. Valid finite final observed ESA CDM risk estimate (risk at the latest CDM).

    Returns:
      - prefix_df: Only CDMs with time_to_tca >= horizon_days for eligible events.
      - targets: Mapping event_uid -> final observed ESA CDM risk estimate.
      - stats: Eligibility counts for auditability.
    """
    targets: Dict[str, float] = {}
    eligible_uids: List[str] = []
    total_events = 0
    dropped_no_prefix = 0
    dropped_no_future = 0
    dropped_invalid_target = 0

    for event_uid, grp in df.groupby("event_uid", sort=False):
        total_events += 1
        tca = grp["time_to_tca"].to_numpy(dtype=float)
        risks = grp[TARGET_COLUMN].to_numpy(dtype=float)
        final_risk = float(risks[-1])

        if not np.isfinite(final_risk):
            dropped_invalid_target += 1
            continue

        has_prefix = bool(np.any(tca >= horizon_days))
        if not has_prefix:
            dropped_no_prefix += 1
            continue

        if require_future_target and not bool(np.any(tca < horizon_days)):
            dropped_no_future += 1
            continue

        eligible_uids.append(event_uid)
        targets[event_uid] = final_risk

    prefix_df = df[
        df["event_uid"].isin(set(eligible_uids)) & (df["time_to_tca"] >= horizon_days)
    ].copy()
    prefix_df = prefix_df.sort_values(
        by=["event_uid", "time_to_tca"], ascending=[True, False], kind="mergesort"
    ).reset_index(drop=True)

    stats = {
        "horizon_days": horizon_days,
        "total_events_inspected": total_events,
        "eligible_events": len(eligible_uids),
        "dropped_no_prefix": dropped_no_prefix,
        "dropped_no_future": dropped_no_future,
        "dropped_invalid_target": dropped_invalid_target,
        "causal_prefix_rows": len(prefix_df),
    }
    return prefix_df, targets, stats


def split_events_stratified(
    event_targets: Dict[str, float],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Deterministically split event_uids into train/val stratified across risk regimes:
      0: floor (-30.0)
      1: low/moderate (-30.0, -6.0)
      2: elevated/high (>= -6.0)
    """
    rng = np.random.default_rng(seed)
    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: []}

    for uid in sorted(event_targets.keys()):
        r = event_targets[uid]
        if r <= -29.999:
            buckets[0].append(uid)
        elif r < -6.0:
            buckets[1].append(uid)
        else:
            buckets[2].append(uid)

    train_uids: List[str] = []
    val_uids: List[str] = []

    for bucket_uids in buckets.values():
        arr = np.array(bucket_uids, dtype=object)
        rng.shuffle(arr)
        n_val = max(1, int(round(len(arr) * val_fraction))) if len(arr) > 1 else 0
        val_uids.extend(arr[:n_val].tolist())
        train_uids.extend(arr[n_val:].tolist())

    assert_no_event_overlap(train_uids, val_uids)
    return sorted(train_uids), sorted(val_uids)


def get_numeric_and_categorical_columns(input_columns: List[str]) -> Tuple[List[str], List[str]]:
    """Partition model input columns into numeric and categorical lists."""
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in input_columns]
    num_cols = [c for c in input_columns if c not in cat_cols]
    return num_cols, cat_cols
