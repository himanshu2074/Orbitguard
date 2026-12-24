"""Core two-body orbital mechanics constants and Keplerian/ECI conversions.

Internal physical units:
- Distance: kilometres (km)
- Time: seconds (s)
- Velocity: kilometres per second (km/s)
- Angles: radians (rad) unless explicitly suffixed `_deg`
- Earth gravitational parameter: MU_EARTH = 398600.4418 km^3/s^2 (WGS-84 / IERS)
- Earth equatorial radius: R_EARTH_KM = 6378.137 km (WGS-84)
- J2 zonal harmonic: J2_EARTH = 1.08262668e-3
"""

import math
from typing import Dict, Tuple

import numpy as np

MU_EARTH = 398600.4418  # km^3 / s^2
R_EARTH_KM = 6378.137   # km
J2_EARTH = 1.08262668e-3
OMEGA_EARTH = 7.2921150e-5  # rad/s (Earth sidereal rotation rate)


def orbital_period_seconds(semi_major_axis_km: float, mu: float = MU_EARTH) -> float:
    """Compute Keplerian orbital period T = 2*pi * sqrt(a^3 / mu) in seconds."""
    if semi_major_axis_km <= 0:
        raise ValueError("Semi-major axis must be positive.")
    return float(2.0 * math.pi * math.sqrt((semi_major_axis_km ** 3) / mu))


def specific_mechanical_energy(r_eci: np.ndarray, v_eci: np.ndarray, mu: float = MU_EARTH) -> float:
    """Compute specific orbital energy epsilon = v^2 / 2 - mu / |r| (km^2/s^2)."""
    r_norm = float(np.linalg.norm(r_eci))
    v_norm = float(np.linalg.norm(v_eci))
    return 0.5 * (v_norm ** 2) - mu / r_norm


def specific_angular_momentum(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Compute specific angular momentum vector h = r x v (km^2/s)."""
    return np.cross(r_eci, v_eci)


def keplerian_to_eci(
    sma_km: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    true_anomaly_deg: float,
    mu: float = MU_EARTH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert classical Keplerian elements (a, e, i, Omega, omega, nu) to ECI (r, v)."""
    if not (0.0 <= ecc < 1.0):
        raise ValueError("Elliptical orbit eccentricity must satisfy 0 <= e < 1.")

    inc = math.radians(inc_deg)
    raan = math.radians(raan_deg)
    argp = math.radians(argp_deg)
    nu = math.radians(true_anomaly_deg)

    p = sma_km * (1.0 - ecc ** 2)
    r_mag = p / (1.0 + ecc * math.cos(nu))

    # Position & velocity in perifocal (PQW) frame
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0], dtype=np.float64)
    fac = math.sqrt(mu / p)
    v_pqw = np.array([-fac * math.sin(nu), fac * (ecc + math.cos(nu)), 0.0], dtype=np.float64)

    # Rotation PQW -> ECI
    cO, sO = math.cos(raan), math.sin(raan)
    co, so = math.cos(argp), math.sin(argp)
    ci, si = math.cos(inc), math.sin(inc)

    rot = np.array(
        [
            [cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si],
            [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
            [so * si, co * si, ci],
        ],
        dtype=np.float64,
    )
    return rot @ r_pqw, rot @ v_pqw


def eci_to_keplerian(r_eci: np.ndarray, v_eci: np.ndarray, mu: float = MU_EARTH) -> Dict[str, float]:
    """Convert ECI state (r, v) to classical orbital elements for deviation/telemetry reporting."""
    r = np.asarray(r_eci, dtype=np.float64)
    v = np.asarray(v_eci, dtype=np.float64)
    r_mag = float(np.linalg.norm(r))
    v_mag = float(np.linalg.norm(v))

    h = np.cross(r, v)
    h_mag = float(np.linalg.norm(h))
    k_hat = np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(k_hat, h)
    n_mag = float(np.linalg.norm(n_vec))

    e_vec = ((v_mag ** 2 - mu / r_mag) * r - float(np.dot(r, v)) * v) / mu
    ecc = float(np.linalg.norm(e_vec))

    energy = 0.5 * (v_mag ** 2) - mu / r_mag
    sma_km = -mu / (2.0 * energy) if abs(energy) > 1e-12 else float("inf")

    inc_rad = math.acos(max(-1.0, min(1.0, float(h[2] / max(h_mag, 1e-12)))))

    raan_rad = 0.0
    if n_mag > 1e-10:
        raan_rad = math.acos(max(-1.0, min(1.0, float(n_vec[0] / n_mag))))
        if n_vec[1] < 0:
            raan_rad = 2.0 * math.pi - raan_rad

    argp_rad = 0.0
    if n_mag > 1e-10 and ecc > 1e-10:
        argp_rad = math.acos(max(-1.0, min(1.0, float(np.dot(n_vec, e_vec) / (n_mag * ecc)))))
        if e_vec[2] < 0:
            argp_rad = 2.0 * math.pi - argp_rad

    nu_rad = 0.0
    if ecc > 1e-10:
        nu_rad = math.acos(max(-1.0, min(1.0, float(np.dot(e_vec, r) / (ecc * r_mag)))))
        if float(np.dot(r, v)) < 0:
            nu_rad = 2.0 * math.pi - nu_rad

    period_s = orbital_period_seconds(sma_km, mu) if math.isfinite(sma_km) and sma_km > 0 else 0.0
    altitude_km = r_mag - R_EARTH_KM
    return {
        "sma_km": round(sma_km, 4),
        "eccentricity": round(ecc, 6),
        "inclination_deg": round(math.degrees(inc_rad), 4),
        "raan_deg": round(math.degrees(raan_rad), 4),
        "argp_deg": round(math.degrees(argp_rad), 4),
        "true_anomaly_deg": round(math.degrees(nu_rad), 4),
        "period_s": round(period_s, 2),
        "altitude_km": round(altitude_km, 3),
        "speed_km_s": round(v_mag, 5),
    }
