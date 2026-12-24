"""Coordinate transformations between ECI, ECEF, and local RTN frames.

Conventions:
- ECI (Earth-Centered Inertial, J2000-like): +X vernal equinox, +Z celestial north, +Y = Z x X.
- Three.js display mapping (purely visual orientation): Three.js (+X, +Y, +Z) = ECI (X, Z, -Y)
  so Earth's north pole aligns with Three.js +Y while preserving right-handedness.
- RTN (Radial, Transverse/In-Track, Normal/Cross-Track):
  R_hat = r / |r|
  N_hat = (r x v) / |r x v|
  T_hat = N_hat x R_hat
"""

import math
from typing import Tuple

import numpy as np

from backend.app.simulation.orbital_mechanics import OMEGA_EARTH


def rtn_frame_matrix(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Return 3x3 orthonormal matrix whose columns are [R_hat, T_hat, N_hat] in ECI."""
    r = np.asarray(r_eci, dtype=np.float64)
    v = np.asarray(v_eci, dtype=np.float64)
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)
    return np.column_stack([r_hat, t_hat, n_hat])


def rtn_to_eci_vector(vec_rtn: np.ndarray, r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Transform a vector (e.g., impulsive delta-v) from spacecraft RTN frame to ECI."""
    rot = rtn_frame_matrix(r_eci, v_eci)
    return rot @ np.asarray(vec_rtn, dtype=np.float64)


def eci_to_rtn_vector(vec_eci: np.ndarray, r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Transform a vector from ECI into the spacecraft's local RTN frame."""
    rot = rtn_frame_matrix(r_eci, v_eci)
    return rot.T @ np.asarray(vec_eci, dtype=np.float64)


def relative_state_rtn(
    r_target_eci: np.ndarray,
    v_target_eci: np.ndarray,
    r_chaser_eci: np.ndarray,
    v_chaser_eci: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute chaser relative position and velocity expressed in target RTN frame."""
    rot = rtn_frame_matrix(r_target_eci, v_target_eci)
    dr_eci = np.asarray(r_chaser_eci, dtype=np.float64) - np.asarray(r_target_eci, dtype=np.float64)
    dv_eci = np.asarray(v_chaser_eci, dtype=np.float64) - np.asarray(v_target_eci, dtype=np.float64)
    return rot.T @ dr_eci, rot.T @ dv_eci


def eci_to_ecef(r_eci: np.ndarray, elapsed_seconds: float) -> np.ndarray:
    """Rotate ECI position into ECEF assuming Greenwich sidereal angle = omega_E * t."""
    theta = OMEGA_EARTH * elapsed_seconds
    c, s = math.cos(theta), math.sin(theta)
    rot_z = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ np.asarray(r_eci, dtype=np.float64)


def ecef_to_eci(r_ecef: np.ndarray, elapsed_seconds: float) -> np.ndarray:
    """Inverse rotation from ECEF back to ECI."""
    theta = OMEGA_EARTH * elapsed_seconds
    c, s = math.cos(theta), math.sin(theta)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ np.asarray(r_ecef, dtype=np.float64)
