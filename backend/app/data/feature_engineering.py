"""Causal tabular feature engineering for XGBoost (strictly prefix-only, no future peeking)."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.app.data.preprocessing import ESAPreprocessor, signed_log1p

DYNAMICS_TRACKED_COLS = [
    "miss_distance",
    "relative_speed",
    "mahalanobis_distance",
    "t_sigma_r",
    "c_sigma_r",
    "t_sigma_t",
    "c_sigma_t",
]


def get_engineered_feature_names(base_feature_names: List[str]) -> List[str]:
    """Return deterministic ordered list of XGBoost tabular feature names."""
    extra = [
        "seq_n_obs_prefix",
        "seq_tca_first",
        "seq_tca_last",
        "seq_tca_span",
        "raw_min_miss_log1p",
        "raw_last_miss_log1p",
        "raw_miss_delta_log1p",
    ]
    for col in DYNAMICS_TRACKED_COLS:
        extra.extend([f"dyn_{col}_delta", f"dyn_{col}_slope"])
    return list(base_feature_names) + extra


def build_causal_tabular_features(
    prefix_df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    targets: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray | None, List[str], List[str]]:
    """
    Aggregate each event's causal observation prefix (>= H) into one feature vector per event.

    All dynamics (deltas, slopes, min miss distance) are computed exclusively from rows
    already inside `prefix_df` (time_to_tca >= H).
    """
    base_matrix = preprocessor.transform(prefix_df)
    feature_names = get_engineered_feature_names(preprocessor.output_feature_names)
    col_to_idx = {name: i for i, name in enumerate(preprocessor.output_feature_names)}
    tracked_indices = [col_to_idx[c] for c in DYNAMICS_TRACKED_COLS]

    event_uids: List[str] = []
    rows_out: List[np.ndarray] = []
    y_out: List[float] = []

    # Group using index spans on sorted prefix_df
    uids_arr = prefix_df["event_uid"].to_numpy()
    tca_arr = prefix_df["time_to_tca"].to_numpy(dtype=np.float64)
    miss_raw_arr = pd.to_numeric(prefix_df["miss_distance"], errors="coerce").to_numpy(dtype=np.float64)

    # Identify contiguous event groups (or fallback via groupby indices)
    grouped_indices = prefix_df.groupby("event_uid", sort=False).indices

    for event_uid, idxs in grouped_indices.items():
        # Ensure descending time_to_tca order inside the event
        order = np.argsort(-tca_arr[idxs], kind="mergesort")
        e_idxs = idxs[order]

        latest_base = base_matrix[e_idxs[-1]]
        tca_seq = tca_arr[e_idxs]
        n_obs = float(len(e_idxs))
        tca_first = float(tca_seq[0])
        tca_last = float(tca_seq[-1])
        tca_span = max(0.0, tca_first - tca_last)

        miss_vals = miss_raw_arr[e_idxs]
        finite_miss = miss_vals[np.isfinite(miss_vals)]
        if len(finite_miss) > 0:
            min_miss_l = float(signed_log1p(np.array([np.min(finite_miss)]))[0])
            last_miss_l = float(signed_log1p(np.array([finite_miss[-1]]))[0])
            first_miss_l = float(signed_log1p(np.array([finite_miss[0]]))[0])
            miss_delta_l = last_miss_l - first_miss_l
        else:
            min_miss_l, last_miss_l, miss_delta_l = 0.0, 0.0, 0.0

        dyn_feats: List[float] = []
        dt = max(tca_span, 1e-3)
        for col_idx in tracked_indices:
            series = base_matrix[e_idxs, col_idx]
            delta = float(series[-1] - series[0]) if len(series) > 1 else 0.0
            slope = float(delta / dt) if len(series) > 1 else 0.0
            dyn_feats.extend([delta, slope])

        summary_vec = np.array(
            [n_obs, tca_first, tca_last, tca_span, min_miss_l, last_miss_l, miss_delta_l]
            + dyn_feats,
            dtype=np.float32,
        )
        rows_out.append(np.concatenate([latest_base, summary_vec]))
        event_uids.append(str(event_uid))
        if targets is not None:
            y_out.append(float(targets[str(event_uid)]))

    X = np.vstack(rows_out).astype(np.float32) if rows_out else np.empty((0, len(feature_names)), dtype=np.float32)
    y = np.array(y_out, dtype=np.float32) if targets is not None else None
    return X, y, event_uids, feature_names
