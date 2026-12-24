"""Documented ESA Conjunction Data Message (CDM) feature schema contract."""

from hashlib import sha256
import json
from typing import Dict, List

FEATURE_SCHEMA_VERSION = "esa_cdm_v1"

TARGET_COLUMN = "risk"
ID_COLUMNS = ["event_id", "mission_id"]
LEAKAGE_RISK_COLUMNS = ["max_risk_estimate", "max_risk_scaling"]
EXCLUDED_COLUMNS = [TARGET_COLUMN, *ID_COLUMNS, *LEAKAGE_RISK_COLUMNS]

CATEGORICAL_COLUMNS = ["c_object_type"]
KNOWN_C_OBJECT_TYPES = ["DEBRIS", "PAYLOAD", "ROCKET BODY", "TBA", "UNKNOWN"]

# Columns with extreme dynamic range, zeros, or negative outliers (e.g. c_position_covariance_det < 0)
SIGNED_LOG_COLUMNS = [
    "miss_distance",
    "relative_speed",
    "mahalanobis_distance",
    "t_position_covariance_det",
    "c_position_covariance_det",
    "t_sigma_r",
    "c_sigma_r",
    "t_sigma_t",
    "c_sigma_t",
    "t_sigma_n",
    "c_sigma_n",
    "t_sigma_rdot",
    "c_sigma_rdot",
    "t_sigma_tdot",
    "c_sigma_tdot",
    "t_sigma_ndot",
    "c_sigma_ndot",
    "t_rcs_estimate",
    "c_rcs_estimate",
    "t_sedr",
    "c_sedr",
    "t_weighted_rms",
    "c_weighted_rms",
]

# Representative missingness-group anchors observed in Phase 0 audit
MISSING_INDICATOR_GROUPS: Dict[str, List[str]] = {
    "missing_c_rcs": ["c_rcs_estimate"],
    "missing_t_rcs": ["t_rcs_estimate"],
    "missing_t_vel_cov": ["t_crdot_r", "t_sigma_rdot"],
    "missing_c_vel_cov": ["c_crdot_r", "c_sigma_rdot"],
    "missing_space_weather": ["F10", "F3M", "SSN", "AP"],
    "missing_c_od_state": ["c_weighted_rms", "c_sigma_r"],
}


def compute_schema_fingerprint(raw_columns: List[str], model_feature_columns: List[str]) -> str:
    """Compute a deterministic fingerprint tying a trained bundle to exact feature order."""
    payload = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "excluded_columns": EXCLUDED_COLUMNS,
        "raw_columns": raw_columns,
        "model_feature_columns": model_feature_columns,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return sha256(encoded).hexdigest()[:16]
