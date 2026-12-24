"""Variable-length padded sequence builder with attention masks for LSTM and Transformer."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.data.preprocessing import ESAPreprocessor


@dataclass
class SequenceBatchData:
    """Padded event sequences ordered chronologically toward TCA (descending time_to_tca)."""

    features: np.ndarray        # (N, max_len, D)
    time_to_tca: np.ndarray     # (N, max_len)
    valid_mask: np.ndarray      # (N, max_len) bool: True for real observation, False for padding
    lengths: np.ndarray         # (N,) int64
    event_uids: List[str]
    targets: Optional[np.ndarray] = None  # (N,) float32


def build_event_sequences(
    prefix_df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    targets: Optional[Dict[str, float]] = None,
    max_seq_len: int = 24,
) -> SequenceBatchData:
    """
    Build padded causal sequences (batch_first) from `prefix_df`.

    Handles single-observation events (len == 1) and truncates only from the oldest
    head if a sequence exceeds `max_seq_len` (preserving the latest observations near cutoff).
    """
    scaled_rows = preprocessor.transform(prefix_df)
    n_features = scaled_rows.shape[1]
    tca_all = prefix_df["time_to_tca"].to_numpy(dtype=np.float32)

    grouped = prefix_df.groupby("event_uid", sort=False).indices
    n_events = len(grouped)

    features = np.zeros((n_events, max_seq_len, n_features), dtype=np.float32)
    time_to_tca = np.zeros((n_events, max_seq_len), dtype=np.float32)
    valid_mask = np.zeros((n_events, max_seq_len), dtype=bool)
    lengths = np.zeros(n_events, dtype=np.int64)
    event_uids: List[str] = []
    y_list: List[float] = []

    for row_i, (event_uid, idxs) in enumerate(grouped.items()):
        order = np.argsort(-tca_all[idxs], kind="mergesort")
        e_idxs = idxs[order]
        if len(e_idxs) > max_seq_len:
            e_idxs = e_idxs[-max_seq_len:]

        seq_len = len(e_idxs)
        features[row_i, :seq_len, :] = scaled_rows[e_idxs]
        time_to_tca[row_i, :seq_len] = tca_all[e_idxs]
        valid_mask[row_i, :seq_len] = True
        lengths[row_i] = seq_len
        event_uids.append(str(event_uid))
        if targets is not None:
            y_list.append(float(targets[str(event_uid)]))

    y_arr = np.array(y_list, dtype=np.float32) if targets is not None else None
    return SequenceBatchData(
        features=features,
        time_to_tca=time_to_tca,
        valid_mask=valid_mask,
        lengths=lengths,
        event_uids=event_uids,
        targets=y_arr,
    )
