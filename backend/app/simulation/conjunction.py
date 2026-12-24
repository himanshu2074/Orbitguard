"""Closest-approach (TCA) calculation and conjunction geometry analysis."""

from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from backend.app.simulation.coordinate_transforms import relative_state_rtn
from backend.app.simulation.propagator import propagate_orbit


def compute_closest_approach(
    t_grid: np.ndarray,
    r_target: np.ndarray,
    v_target: np.ndarray,
    r_debris: np.ndarray,
    v_debris: np.ndarray,
    refine: bool = True,
    include_j2: bool = True,
) -> Dict[str, Any]:
    """
    Locate closest-approach index on `t_grid`, then optionally refine sub-step TCA
    around the grid minimum using Brent bounded optimization on propagated states.
    """
    diffs = r_debris - r_target
    dists = np.linalg.norm(diffs, axis=1)
    min_idx = int(np.argmin(dists))
    t_min_grid = float(t_grid[min_idx])
    d_min = float(dists[min_idx])
    rel_v_vec = v_debris[min_idx] - v_target[min_idx]
    rel_speed = float(np.linalg.norm(rel_v_vec))

    r_t_tca = r_target[min_idx]
    v_t_tca = v_target[min_idx]
    r_d_tca = r_debris[min_idx]
    v_d_tca = v_debris[min_idx]

    if refine and len(t_grid) >= 3:
        lo_idx = max(0, min_idx - 1)
        hi_idx = min(len(t_grid) - 1, min_idx + 1)
        t_lo = float(t_grid[lo_idx])
        t_hi = float(t_grid[hi_idx])
        if t_hi > t_lo + 1e-3:
            r0_t, v0_t = r_target[lo_idx], v_target[lo_idx]
            r0_d, v0_d = r_debris[lo_idx], v_debris[lo_idx]

            def _dist_at_tau(tau: float) -> float:
                pt, _ = propagate_orbit(r0_t, v0_t, np.array([tau]), include_j2=include_j2)
                pd_, _ = propagate_orbit(r0_d, v0_d, np.array([tau]), include_j2=include_j2)
                return float(np.linalg.norm(pd_[0] - pt[0]))

            res = minimize_scalar(_dist_at_tau, bounds=(0.0, t_hi - t_lo), method="bounded")
            if res.success and float(res.fun) <= d_min:
                tau_best = float(res.x)
                pt, vt = propagate_orbit(r0_t, v0_t, np.array([tau_best]), include_j2=include_j2)
                pd_, vd = propagate_orbit(r0_d, v0_d, np.array([tau_best]), include_j2=include_j2)
                t_min_grid = t_lo + tau_best
                d_min = float(res.fun)
                r_t_tca, v_t_tca = pt[0], vt[0]
                r_d_tca, v_d_tca = pd_[0], vd[0]
                rel_speed = float(np.linalg.norm(v_d_tca - v_t_tca))

    rel_pos_rtn, rel_vel_rtn = relative_state_rtn(r_t_tca, v_t_tca, r_d_tca, v_d_tca)
    return {
        "tca_seconds": round(t_min_grid, 3),
        "grid_index": min_idx,
        "miss_distance_km": round(d_min, 5),
        "relative_speed_km_s": round(rel_speed, 5),
        "target_position_tca_km": [round(float(x), 4) for x in r_t_tca],
        "debris_position_tca_km": [round(float(x), 4) for x in r_d_tca],
        "relative_position_rtn_km": [round(float(x), 5) for x in rel_pos_rtn],
        "relative_velocity_rtn_km_s": [round(float(x), 5) for x in rel_vel_rtn],
    }
