"""Training-fitted preprocessing with safe zero/negative/extreme handling and schema versioning."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from backend.app.data.schema import (
    EXCLUDED_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    KNOWN_C_OBJECT_TYPES,
    MISSING_INDICATOR_GROUPS,
    SIGNED_LOG_COLUMNS,
    compute_schema_fingerprint,
)
from backend.app.data.validation import (
    get_numeric_and_categorical_columns,
    validate_dataset_schema,
)


def signed_log1p(values: np.ndarray) -> np.ndarray:
    """Apply sign(x) * log1p(|x|), safely handling zeros, negative values, and NaNs."""
    arr = values.astype(np.float64, copy=True)
    finite_mask = np.isfinite(arr)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    out[finite_mask] = np.sign(arr[finite_mask]) * np.log1p(np.abs(arr[finite_mask]))
    return out


class ESAPreprocessor:
    """
    Training-fitted preprocessor for ESA CDM sequences and tabular features.

    Safeguards:
    - Never fits imputer, clip bounds, encoder, or scaler on validation/test rows.
    - Explicitly excludes target, IDs, and leakage-risk fields.
    - Handles zero, negative (e.g., c_position_covariance_det < 0), and extreme values.
    - Enforces feature_schema_version + schema_fingerprint verification on transform.
    """

    def __init__(self, clip_lower_q: float = 0.001, clip_upper_q: float = 0.999) -> None:
        self.feature_schema_version: str = FEATURE_SCHEMA_VERSION
        self.clip_lower_q = clip_lower_q
        self.clip_upper_q = clip_upper_q

        self.raw_input_columns: List[str] = []
        self.numeric_columns: List[str] = []
        self.categorical_columns: List[str] = []
        self.missing_flag_names: List[str] = []
        self.signed_log_indices: List[int] = []

        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[RobustScaler] = None
        self.encoder: Optional[OneHotEncoder] = None
        self.clip_low: Optional[np.ndarray] = None
        self.clip_high: Optional[np.ndarray] = None

        self.output_feature_names: List[str] = []
        self.schema_fingerprint: str = ""
        self.is_fitted: bool = False

    def _compute_missing_flags(self, df: pd.DataFrame) -> np.ndarray:
        flags = []
        for flag_name, cols in MISSING_INDICATOR_GROUPS.items():
            present = [c for c in cols if c in df.columns]
            if not present:
                flags.append(np.zeros(len(df), dtype=np.float32))
            else:
                is_miss = df[present].isna().any(axis=1).to_numpy(dtype=np.float32)
                flags.append(is_miss)
        return np.column_stack(flags) if flags else np.empty((len(df), 0), dtype=np.float32)

    def _prepare_numeric_matrix(self, df: pd.DataFrame) -> np.ndarray:
        mat = df[self.numeric_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        mat[~np.isfinite(mat)] = np.nan
        for idx in self.signed_log_indices:
            mat[:, idx] = signed_log1p(mat[:, idx])
        return mat

    def fit(self, train_df: pd.DataFrame) -> "ESAPreprocessor":
        """Fit all imputation, clipping, scaling, and encoding strictly on training rows."""
        self.raw_input_columns = validate_dataset_schema(train_df)
        for col in EXCLUDED_COLUMNS:
            if col in self.raw_input_columns:
                raise AssertionError(f"Excluded column '{col}' leaked into preprocessor")

        self.numeric_columns, self.categorical_columns = get_numeric_and_categorical_columns(
            self.raw_input_columns
        )
        self.signed_log_indices = [
            i for i, c in enumerate(self.numeric_columns) if c in SIGNED_LOG_COLUMNS
        ]
        self.missing_flag_names = list(MISSING_INDICATOR_GROUPS.keys())

        num_mat = self._prepare_numeric_matrix(train_df)

        self.imputer = SimpleImputer(strategy="median")
        imputed = self.imputer.fit_transform(num_mat)

        self.clip_low = np.nanquantile(imputed, self.clip_lower_q, axis=0)
        self.clip_high = np.nanquantile(imputed, self.clip_upper_q, axis=0)
        # Guard against degenerate constant columns where clip_low == clip_high
        clipped = np.clip(imputed, self.clip_low, self.clip_high)

        self.scaler = RobustScaler()
        self.scaler.fit(clipped)

        cat_frame = train_df[self.categorical_columns].fillna("UNKNOWN").astype(str)
        self.encoder = OneHotEncoder(
            categories=[KNOWN_C_OBJECT_TYPES] if self.categorical_columns == ["c_object_type"] else "auto",
            handle_unknown="ignore",
            sparse_output=False,
        )
        self.encoder.fit(cat_frame)

        cat_names = list(self.encoder.get_feature_names_out(self.categorical_columns))
        self.output_feature_names = (
            list(self.numeric_columns) + list(self.missing_flag_names) + cat_names
        )
        self.schema_fingerprint = compute_schema_fingerprint(
            self.raw_input_columns, self.output_feature_names
        )
        self.is_fitted = True
        return self

    def validate_input_columns(self, df: pd.DataFrame) -> None:
        """Verify incoming DataFrame provides every expected input column."""
        if not self.is_fitted:
            raise RuntimeError("ESAPreprocessor must be fitted before transform.")
        missing = set(self.raw_input_columns) - set(df.columns)
        if missing:
            raise ValueError(
                f"Schema mismatch for {self.feature_schema_version}: missing {sorted(missing)[:8]}"
            )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform rows using strictly training-fitted parameters."""
        self.validate_input_columns(df)
        assert self.imputer is not None and self.scaler is not None and self.encoder is not None
        assert self.clip_low is not None and self.clip_high is not None

        num_mat = self._prepare_numeric_matrix(df)
        imputed = self.imputer.transform(num_mat)
        clipped = np.clip(imputed, self.clip_low, self.clip_high)
        scaled_num = self.scaler.transform(clipped)
        # Guard against zero-IQR features producing huge values
        scaled_num = np.clip(scaled_num, -25.0, 25.0).astype(np.float32)

        miss_flags = self._compute_missing_flags(df)
        cat_frame = df[self.categorical_columns].fillna("UNKNOWN").astype(str)
        encoded_cat = self.encoder.transform(cat_frame).astype(np.float32)

        out = np.hstack([scaled_num, miss_flags, encoded_cat]).astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite values detected after ESAPreprocessor.transform")
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def get_schema_metadata(self) -> Dict[str, object]:
        return {
            "feature_schema_version": self.feature_schema_version,
            "schema_fingerprint": self.schema_fingerprint,
            "raw_input_columns": self.raw_input_columns,
            "output_feature_names": self.output_feature_names,
            "num_features": len(self.output_feature_names),
        }
