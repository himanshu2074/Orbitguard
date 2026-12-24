"""Impulsive avoidance manoeuvre candidate generator in spacecraft RTN coordinates."""

from typing import Dict, List

import numpy as np

# Canonical unit directions in RTN [Radial, Transverse/In-track, Normal/Cross-track]
RTN_DIRECTIONS: Dict[str, np.ndarray] = {
    "+T (Prograde)": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-T (Retrograde)": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+R (Radial Out)": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-R (Radial In)": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+N (Normal)": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-N (Anti-Normal)": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "+T/+N Combined": np.array([0.0, 0.70710678, 0.70710678], dtype=np.float64),
    "-T/+R Combined": np.array([0.70710678, -0.70710678, 0.0], dtype=np.float64),
}


def generate_candidate_burns(
    max_dv_mps: float,
    min_burn_time_s: float,
    max_burn_time_s: float,
    baseline_tca_s: float,
) -> List[Dict[str, object]]:
    """Generate structured impulsive delta-v burn candidates across RTN directions, magnitudes, and times."""
    effective_max_t = min(float(max_burn_time_s), max(float(min_burn_time_s) + 30.0, float(baseline_tca_s) - 60.0))
    effective_min_t = max(10.0, float(min_burn_time_s))
    if effective_max_t <= effective_min_t:
        effective_max_t = effective_min_t + 60.0

    burn_times = np.linspace(effective_min_t, effective_max_t, 4)
    mag_fractions = [0.25, 0.5, 0.75, 1.0]
    candidates: List[Dict[str, object]] = []

    idx = 0
    for t_burn in burn_times:
        for dir_label, unit_vec in RTN_DIRECTIONS.items():
            for frac in mag_fractions:
                dv_mps = float(max_dv_mps) * frac
                if dv_mps <= 1e-4:
                    continue
                idx += 1
                dv_rtn_km_s = unit_vec * (dv_mps / 1000.0)
                candidates.append(
                    {
                        "candidate_id": f"CAND-{idx:03d}",
                        "burn_time_s": round(float(t_burn), 2),
                        "direction_label": dir_label,
                        "dv_mps": round(dv_mps, 4),
                        "dv_rtn_km_s": dv_rtn_km_s,
                    }
                )
    return candidates
