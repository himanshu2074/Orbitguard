"""Orbital propagators: SciPy RK45 (two-body + optional J2) and clearly separated SGP4 TLE helper."""

from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from sgp4.api import Satrec, jday

from backend.app.simulation.orbital_mechanics import J2_EARTH, MU_EARTH, R_EARTH_KM


def _two_body_j2_rhs(
    _t: float,
    state: np.ndarray,
    mu: float = MU_EARTH,
    include_j2: bool = False,
) -> np.ndarray:
    """Equations of motion in ECI (km, km/s) for two-body gravity with optional J2 oblateness."""
    x, y, z, vx, vy, vz = state
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    inv_r3 = 1.0 / (r2 * r)
    factor = -mu * inv_r3

    ax = factor * x
    ay = factor * y
    az = factor * z

    if include_j2:
        z2_over_r2 = (z * z) / r2
        j2_coeff = 1.5 * J2_EARTH * mu * (R_EARTH_KM ** 2) / (r2 * r2 * r)
        ax += j2_coeff * x * (5.0 * z2_over_r2 - 1.0)
        ay += j2_coeff * y * (5.0 * z2_over_r2 - 1.0)
        az += j2_coeff * z * (5.0 * z2_over_r2 - 3.0)

    return np.array([vx, vy, vz, ax, ay, az], dtype=np.float64)


def propagate_orbit(
    r0_km: np.ndarray,
    v0_km_s: np.ndarray,
    t_eval: np.ndarray,
    include_j2: bool = True,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Propagate an ECI state forward/backward across `t_eval` (sorted or monotonic from 0).

    Supports t_eval starting at 0 or arbitrary positive offsets; if t_eval contains
    both negative and positive times around an epoch, propagates forward and backward cleanly.
    Returns (positions_km [N, 3], velocities_km_s [N, 3]).
    """
    t_arr = np.asarray(t_eval, dtype=np.float64)
    y0 = np.concatenate([np.asarray(r0_km, dtype=np.float64), np.asarray(v0_km_s, dtype=np.float64)])

    if len(t_arr) == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    # Split backward (<0) and forward (>=0) relative to t=0 for exact epoch anchoring
    neg_mask = t_arr < 0.0
    pos_mask = ~neg_mask

    positions = np.zeros((len(t_arr), 3), dtype=np.float64)
    velocities = np.zeros((len(t_arr), 3), dtype=np.float64)

    if np.any(pos_mask):
        t_pos = t_arr[pos_mask]
        sol_pos = solve_ivp(
            fun=lambda t, y: _two_body_j2_rhs(t, y, include_j2=include_j2),
            t_span=(0.0, float(np.max(t_pos))),
            y0=y0,
            t_eval=t_pos,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol_pos.success:
            raise RuntimeError(f"Forward orbital propagation failed: {sol_pos.message}")
        positions[pos_mask] = sol_pos.y[:3].T
        velocities[pos_mask] = sol_pos.y[3:].T

    if np.any(neg_mask):
        t_neg = t_arr[neg_mask]
        # Integrate backward with descending evaluation times
        t_neg_desc = t_neg[::-1]
        sol_neg = solve_ivp(
            fun=lambda t, y: _two_body_j2_rhs(t, y, include_j2=include_j2),
            t_span=(0.0, float(np.min(t_neg))),
            y0=y0,
            t_eval=t_neg_desc,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol_neg.success:
            raise RuntimeError(f"Backward orbital propagation failed: {sol_neg.message}")
        positions[neg_mask] = sol_neg.y[:3].T[::-1]
        velocities[neg_mask] = sol_neg.y[3:].T[::-1]

    return positions, velocities


def propagate_sgp4_tle(
    tle_line1: str,
    tle_line2: str,
    epoch_utc: datetime,
    offsets_seconds: np.ndarray,
) -> Dict[str, object]:
    """Propagate a TLE satellite via SGP4 (TEME km, km/s) clearly separated from two-body scenarios."""
    sat = Satrec.twoline2rv(tle_line1.strip(), tle_line2.strip())
    epoch = epoch_utc.astimezone(timezone.utc)
    jd_base, fr_base = jday(
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute, epoch.second + epoch.microsecond * 1e-6
    )

    positions = []
    velocities = []
    for dt_s in offsets_seconds:
        fr_total = fr_base + float(dt_s) / 86400.0
        err, r, v = sat.sgp4(jd_base, fr_total)
        if err != 0:
            raise RuntimeError(f"SGP4 propagation error code {err} at offset {dt_s}s")
        positions.append(r)
        velocities.append(v)

    return {
        "propagation_model": "SGP4_TLE",
        "frame": "TEME",
        "positions_km": np.array(positions, dtype=np.float64),
        "velocities_km_s": np.array(velocities, dtype=np.float64),
    }
