"""PyTorch sequential LSTM model, training loop, early stopping, and checkpointing."""

import copy
import logging
from pathlib import Path

logger = logging.getLogger("orbitalguard.ml.lstm")
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.data.sequence_builder import SequenceBatchData, build_event_sequences
from backend.app.data.validation import build_horizon_dataset
from backend.app.ml.evaluation import (
    compute_regression_metrics,
    compute_residual_histogram,
    compute_risk_band_metrics,
    sample_actual_vs_predicted,
)


def set_reproducible_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class ConjunctionLSTM(nn.Module):
    """Masked, packed PyTorch LSTM regressor for variable-length CDM sequences."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.model_config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        time_to_tca: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        tca_feat = (time_to_tca / 7.0).unsqueeze(-1)
        combined = torch.cat([x, tca_feat], dim=-1)
        h = self.input_proj(combined)

        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )

        # Last valid timestep per event + masked mean pooling
        batch_idx = torch.arange(x.size(0), device=x.device)
        last_out = seq_out[batch_idx, lengths - 1]
        mask_f = valid_mask.unsqueeze(-1).to(seq_out.dtype)
        mean_out = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        pooled = torch.cat([last_out, mean_out], dim=-1)
        return self.head(pooled).squeeze(-1)


def assemble_multihorizon_sequences(
    df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    horizons: Tuple[float, ...] = (2.0, 1.0, 0.5),
    max_seq_len: int = 24,
) -> SequenceBatchData:
    """Assemble causal sequence batches across all requested horizons."""
    feats, tcas, masks, lens, targets, uids = [], [], [], [], [], []
    for h in horizons:
        prefix_df, tgt, _ = build_horizon_dataset(df, horizon_days=h, require_future_target=True)
        if len(prefix_df) == 0:
            continue
        seq = build_event_sequences(prefix_df, preprocessor, tgt, max_seq_len=max_seq_len)
        feats.append(seq.features)
        tcas.append(seq.time_to_tca)
        masks.append(seq.valid_mask)
        lens.append(seq.lengths)
        assert seq.targets is not None
        targets.append(seq.targets)
        uids.extend(seq.event_uids)

    return SequenceBatchData(
        features=np.concatenate(feats, axis=0),
        time_to_tca=np.concatenate(tcas, axis=0),
        valid_mask=np.concatenate(masks, axis=0),
        lengths=np.concatenate(lens, axis=0),
        event_uids=uids,
        targets=np.concatenate(targets, axis=0),
    )


def _predict_sequence_batch(model: nn.Module, seq: SequenceBatchData, batch_size: int = 256) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    n = len(seq.lengths)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = torch.from_numpy(seq.features[start:end])
            tca = torch.from_numpy(seq.time_to_tca[start:end])
            mask = torch.from_numpy(seq.valid_mask[start:end])
            lens = torch.from_numpy(seq.lengths[start:end])
            out = model(x, tca, mask, lens).cpu().numpy()
            preds.append(out)
    return np.clip(np.concatenate(preds, axis=0), -30.0, 0.0)


def train_lstm_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    preprocessor: ESAPreprocessor,
    horizons: Tuple[float, ...] = (2.0, 1.0, 0.5),
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    epochs: int = 22,
    batch_size: int = 128,
    patience: int = 5,
    seed: int = 42,
    max_seq_len: int = 24,
) -> Tuple[ConjunctionLSTM, Dict[str, Any]]:
    """Train PyTorch LSTM with early stopping and evaluate per horizon at the event level."""
    set_reproducible_seed(seed)

    train_seq = assemble_multihorizon_sequences(train_df, preprocessor, horizons, max_seq_len)
    val_seq = assemble_multihorizon_sequences(val_df, preprocessor, horizons, max_seq_len)
    assert train_seq.targets is not None and val_seq.targets is not None

    train_ds = TensorDataset(
        torch.from_numpy(train_seq.features),
        torch.from_numpy(train_seq.time_to_tca),
        torch.from_numpy(train_seq.valid_mask),
        torch.from_numpy(train_seq.lengths),
        torch.from_numpy(train_seq.targets),
    )
    val_ds = TensorDataset(
        torch.from_numpy(val_seq.features),
        torch.from_numpy(val_seq.time_to_tca),
        torch.from_numpy(val_seq.valid_mask),
        torch.from_numpy(val_seq.lengths),
        torch.from_numpy(val_seq.targets),
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = ConjunctionLSTM(
        input_dim=train_seq.features.shape[2],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_sq_err = 0.0
        tr_count = 0
        for bx, btca, bmask, blen, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx, btca, bmask, blen)
            loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_sq_err += float(loss.item()) * len(by)
            tr_count += len(by)

        train_rmse = float(np.sqrt(tr_sq_err / max(tr_count, 1)))

        model.eval()
        va_sq_err = 0.0
        va_count = 0
        with torch.no_grad():
            for bx, btca, bmask, blen, by in val_loader:
                pred = model(bx, btca, bmask, blen)
                loss = criterion(pred, by)
                va_sq_err += float(loss.item()) * len(by)
                va_count += len(by)

        val_rmse = float(np.sqrt(va_sq_err / max(va_count, 1)))
        scheduler.step(val_rmse)

        train_loss_hist.append(round(train_rmse, 5))
        val_loss_hist.append(round(val_rmse, 5))
        logger.info("LSTM epoch %d/%d | train_rmse=%.4f | val_rmse=%.4f", epoch, epochs, train_rmse, val_rmse)

        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Event-level evaluation at each horizon on untouched val_df
    horizon_results: Dict[str, Any] = {}
    primary_preds: Optional[np.ndarray] = None
    primary_true: Optional[np.ndarray] = None
    primary_uids: List[str] = []

    for h in horizons:
        prefix_val, targets_val, stats_val = build_horizon_dataset(
            val_df, horizon_days=h, require_future_target=True
        )
        seq_h = build_event_sequences(prefix_val, preprocessor, targets_val, max_seq_len=max_seq_len)
        preds_h = _predict_sequence_batch(model, seq_h)
        assert seq_h.targets is not None
        metrics_h = compute_regression_metrics(seq_h.targets, preds_h)
        horizon_results[str(h)] = {
            "horizon_days": h,
            "eligibility": stats_val,
            "metrics": metrics_h,
            "risk_bands": compute_risk_band_metrics(seq_h.targets, preds_h),
        }
        if abs(h - 2.0) < 1e-6:
            primary_preds = preds_h
            primary_true = seq_h.targets
            primary_uids = seq_h.event_uids

    report: Dict[str, Any] = {
        "hyperparameters": {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "batch_size": batch_size,
            "max_seq_len": max_seq_len,
            "seed": seed,
        },
        "best_epoch": best_epoch,
        "loss_history": {
            "metric": "RMSE",
            "epochs": list(range(1, len(train_loss_hist) + 1)),
            "train_loss": train_loss_hist,
            "val_loss": val_loss_hist,
        },
        "horizon_metrics": horizon_results,
        "primary_horizon_days": 2.0,
        "primary_metrics": horizon_results["2.0"]["metrics"],
        "risk_bands_h2": horizon_results["2.0"]["risk_bands"],
        "residuals_h2": (
            compute_residual_histogram(primary_true, primary_preds)
            if primary_true is not None and primary_preds is not None
            else []
        ),
        "actual_vs_predicted_h2": (
            sample_actual_vs_predicted(primary_uids, primary_true, primary_preds)
            if primary_true is not None and primary_preds is not None
            else []
        ),
    }
    return model, report


def save_lstm_weights(model: ConjunctionLSTM, bundle_dir: Path) -> None:
    torch.save(
        {
            "model_config": model.model_config,
            "state_dict": model.state_dict(),
        },
        bundle_dir / "checkpoint.pt",
    )
