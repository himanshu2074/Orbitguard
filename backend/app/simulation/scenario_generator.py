"""Deterministic, versioned orbital conjunction scenarios for 3D simulation and avoidance."""

from typing import Any, Dict, List

import numpy as np

from backend.app.simulation.collision_detection import compute_simulated_risk_proxy
from backend.app.simulation.conjunction import compute_closest_approach
from backend.app.simulation.orbital_mechanics import eci_to_keplerian, keplerian_to_eci
from backend.app.simulation.propagator import propagate_orbit


SCENARIO_CATALOG_VERSION = "sim_scenarios_v1"


def _build_conjunction_pair(
    sma_km: float,
    ecc: float,
    inc_deg: float,
    raan_deg: float,
    argp_deg: float,
    tca_nu_deg: float,
    tca_offset_s: float,
    debris_crossing_angle_deg: float,
    debris_miss_offset_rtn_km: np.ndarray,
    debris_ecc_delta: float,
    include_j2: bool,
) -> Dict[str, Any]:
    """
    Construct a reproducible conjunction pair where the target and primary debris pass near
    a known orbital encounter point around `tca_offset_s`, then back-propagate to t=0.
    """
    r_t_tca, v_t_tca = keplerian_to_eci(sma_km, ecc, inc_deg, raan_deg, argp_deg, tca_nu_deg)

    # Construct primary debris velocity at TCA with realistic crossing angle
    r_hat = r_t_tca / np.linalg.norm(r_t_tca)
    theta = np.radians(debris_crossing_angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    # Rodrigues rotation of v_t_tca around r_hat (gives realistic orbital intersection speed)
    v_rot = (
        v_t_tca * c
        + np.cross(r_hat, v_t_tca) * s
        + r_hat * np.dot(r_hat, v_t_tca) * (1.0 - c)
    )
    v_d_tca = v_rot * (1.0 + debris_ecc_delta)

    # Offset debris position in target RTN frame at TCA
    h_hat = np.cross(r_t_tca, v_t_tca)
    n_hat = h_hat / np.linalg.norm(h_hat)
    t_hat = np.cross(n_hat, r_hat)
    rot_rtn = np.column_stack([r_hat, t_hat, n_hat])
    r_d_tca = r_t_tca + rot_rtn @ debris_miss_offset_rtn_km

    # Back-propagate from t=tca_offset_s to t=0 so forward simulation runs cleanly from t=0
    t_back = np.array([-tca_offset_s], dtype=np.float64)
    r0_t, v0_t = propagate_orbit(r_t_tca, v_t_tca, t_back, include_j2=include_j2)
    r0_d, v0_d = propagate_orbit(r_d_tca, v_d_tca, t_back, include_j2=include_j2)

    return {
        "target_r0_km": r0_t[0],
        "target_v0_km_s": v0_t[0],
        "debris_r0_km": r0_d[0],
        "debris_v0_km_s": v0_d[0],
    }


def _make_background_debris(
    seed: int,
    base_sma_km: float,
    count: int,
    include_j2: bool,
) -> List[Dict[str, Any]]:
    """Generate deterministic non-colliding catalog debris objects for orbital context."""
    rng = np.random.default_rng(seed)
    items = []
    for idx in range(count):
        sma = base_sma_km + float(rng.uniform(-140.0, 180.0))
        ecc = float(rng.uniform(0.0005, 0.015))
        inc = float(rng.uniform(35.0, 99.0))
        raan = float(rng.uniform(0.0, 360.0))
        argp = float(rng.uniform(0.0, 360.0))
        nu = float(rng.uniform(0.0, 360.0))
        r0, v0 = keplerian_to_eci(sma, ecc, inc, raan, argp, nu)
        items.append(
            {
                "id": f"DEB-BG-{idx + 1:02d}",
                "name": f"Catalog Fragment #{idx + 1}",
                "kind": "ROCKET BODY" if idx % 3 == 0 else "DEBRIS",
                "r0_km": r0,
                "v0_km_s": v0,
                "include_j2": include_j2,
            }
        )
    return items


SCENARIO_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "scenario_id": "leo_sso_conjunction_v1",
        "scenario_version": SCENARIO_CATALOG_VERSION,
        "name": "SSO-780 Sentinel Head-On Conjunction",
        "description": "Sun-synchronous Earth-observation spacecraft encountering an uncontrolled Kosmos-class debris fragment at ~14.2 km/s relative velocity.",
        "epoch_utc": "2026-11-25T00:00:00Z",
        "regime": "LEO Sun-Synchronous (~780 km)",
        "spacecraft_name": "OG-Sentinel-1",
        "primary_debris_name": "DEB-44918 (Fragment)",
        "include_j2": True,
        "duration_seconds": 5800.0,
        "dt_seconds": 25.0,
        "tca_target_seconds": 2400.0,
        "seed": 101,
        "default_constraints": {
            "max_dv_mps": 3.5,
            "min_safe_miss_distance_km": 4.5,
            "max_orbit_deviation_km": 8.0,
            "min_burn_time_s": 300.0,
            "max_burn_time_s": 2100.0,
        },
        "orbit_params": dict(
            sma_km=7158.0,
            ecc=0.0014,
            inc_deg=98.5,
            raan_deg=42.0,
            argp_deg=90.0,
            tca_nu_deg=110.0,
            tca_offset_s=2400.0,
            debris_crossing_angle_deg=142.0,
            debris_miss_offset_rtn_km=np.array([0.16, 0.08, -0.09]),
            debris_ecc_delta=0.008,
            include_j2=True,
        ),
        "bg_debris_count": 5,
    },
    {
        "scenario_id": "iss_altitude_crossing_v1",
        "scenario_version": SCENARIO_CATALOG_VERSION,
        "name": "LEO-420 Station-Band Lateral Crossing",
        "description": "Low-Earth crewed-band inclination crossing with tight ~0.28 km baseline miss distance.",
        "epoch_utc": "2026-11-25T02:00:00Z",
        "regime": "LEO 420 km (51.6° inc)",
        "spacecraft_name": "OG-Orbiter-Alpha",
        "primary_debris_name": "DEB-39021 (Payload Adapter)",
        "include_j2": True,
        "duration_seconds": 5500.0,
        "dt_seconds": 25.0,
        "tca_target_seconds": 2100.0,
        "seed": 202,
        "default_constraints": {
            "max_dv_mps": 4.0,
            "min_safe_miss_distance_km": 5.0,
            "max_orbit_deviation_km": 10.0,
            "min_burn_time_s": 250.0,
            "max_burn_time_s": 1800.0,
        },
        "orbit_params": dict(
            sma_km=6798.0,
            ecc=0.0008,
            inc_deg=51.6,
            raan_deg=115.0,
            argp_deg=40.0,
            tca_nu_deg=75.0,
            tca_offset_s=2100.0,
            debris_crossing_angle_deg=88.0,
            debris_miss_offset_rtn_km=np.array([-0.21, 0.14, 0.11]),
            debris_ecc_delta=-0.006,
            include_j2=True,
        ),
        "bg_debris_count": 4,
    },
    {
        "scenario_id": "starlink_shell_overtake_v1",
        "scenario_version": SCENARIO_CATALOG_VERSION,
        "name": "LEO-550 Co-Planar Overtake Conjunction",
        "description": "Low relative-speed overtake encounter in a congested 550 km shell requiring radial/transverse separation.",
        "epoch_utc": "2026-11-25T04:00:00Z",
        "regime": "LEO 550 km (53.2° inc)",
        "spacecraft_name": "OG-Relay-07",
        "primary_debris_name": "DEB-51104 (Spent Stage)",
        "include_j2": True,
        "duration_seconds": 5700.0,
        "dt_seconds": 25.0,
        "tca_target_seconds": 2500.0,
        "seed": 303,
        "default_constraints": {
            "max_dv_mps": 3.0,
            "min_safe_miss_distance_km": 4.0,
            "max_orbit_deviation_km": 7.5,
            "min_burn_time_s": 300.0,
            "max_burn_time_s": 2200.0,
        },
        "orbit_params": dict(
            sma_km=6928.0,
            ecc=0.0021,
            inc_deg=53.2,
            raan_deg=210.0,
            argp_deg=15.0,
            tca_nu_deg=150.0,
            tca_offset_s=2500.0,
            debris_crossing_angle_deg=28.0,
            debris_miss_offset_rtn_km=np.array([0.32, -0.15, 0.18]),
            debris_ecc_delta=0.015,
            include_j2=True,
        ),
        "bg_debris_count": 5,
    },
    {
        "scenario_id": "tight_budget_stress_test_v1",
        "scenario_version": SCENARIO_CATALOG_VERSION,
        "name": "LEO-680 Fuel-Constrained Stress Scenario",
        "description": "High-risk 0.09 km conjunction with tight default fuel cap designed to demonstrate feasible vs infeasible burn constraint boundaries.",
        "epoch_utc": "2026-11-25T06:00:00Z",
        "regime": "LEO 680 km (97.9° inc)",
        "spacecraft_name": "OG-Surveyor-3",
        "primary_debris_name": "DEB-60412 (Defunct Bus)",
        "include_j2": False,
        "duration_seconds": 5900.0,
        "dt_seconds": 25.0,
        "tca_target_seconds": 2200.0,
        "seed": 404,
        "default_constraints": {
            "max_dv_mps": 0.4,
            "min_safe_miss_distance_km": 8.0,
            "max_orbit_deviation_km": 4.0,
            "min_burn_time_s": 1200.0,
            "max_burn_time_s": 2000.0,
        },
        "orbit_params": dict(
            sma_km=7058.0,
            ecc=0.001,
            inc_deg=97.9,
            raan_deg=300.0,
            argp_deg=60.0,
            tca_nu_deg=45.0,
            tca_offset_s=2200.0,
            debris_crossing_angle_deg=118.0,
            debris_miss_offset_rtn_km=np.array([0.06, -0.05, 0.04]),
            debris_ecc_delta=0.005,
            include_j2=False,
        ),
        "bg_debris_count": 3,
    },
]


def list_scenario_summaries() -> List[Dict[str, Any]]:
    """Return metadata for all deterministic reproducible simulation scenarios."""
    return [
        {
            "scenario_id": s["scenario_id"],
            "scenario_version": s["scenario_version"],
            "name": s["name"],
            "description": s["description"],
            "epoch_utc": s["epoch_utc"],
            "regime": s["regime"],
            "spacecraft_name": s["spacecraft_name"],
            "primary_debris_name": s["primary_debris_name"],
            "include_j2": s["include_j2"],
            "duration_seconds": s["duration_seconds"],
            "dt_seconds": s["dt_seconds"],
            "seed": s["seed"],
            "default_constraints": s["default_constraints"],
            "data_source": "SIMULATED_PHYSICS",
        }
        for s in SCENARIO_DEFINITIONS
    ]


def get_scenario_definition(scenario_id: str) -> Dict[str, Any]:
    for s in SCENARIO_DEFINITIONS:
        if s["scenario_id"] == scenario_id:
            return s
    raise KeyError(f"Unknown simulation scenario '{scenario_id}'.")


def run_simulation_scenario(
    scenario_id: str,
    include_j2: bool | None = None,
    duration_seconds: float | None = None,
    dt_seconds: float | None = None,
) -> Dict[str, Any]:
    """Propagate a reproducible scenario from t=0 and return exact ECI trajectories & telemetry."""
    defn = get_scenario_definition(scenario_id)
    use_j2 = defn["include_j2"] if include_j2 is None else include_j2
    dur = float(duration_seconds or defn["duration_seconds"])
    dt = float(dt_seconds or defn["dt_seconds"])

    pair = _build_conjunction_pair(**defn["orbit_params"])
    t_grid = np.arange(0.0, dur + 0.5 * dt, dt, dtype=np.float64)

    r_target, v_target = propagate_orbit(
        pair["target_r0_km"], pair["target_v0_km_s"], t_grid, include_j2=use_j2
    )
    r_debris, v_debris = propagate_orbit(
        pair["debris_r0_km"], pair["debris_v0_km_s"], t_grid, include_j2=use_j2
    )

    closest = compute_closest_approach(
        t_grid, r_target, v_target, r_debris, v_debris, refine=True, include_j2=use_j2
    )
    proxy = compute_simulated_risk_proxy(
        closest["miss_distance_km"], closest["relative_speed_km_s"]
    )

    bg_defs = _make_background_debris(
        seed=defn["seed"],
        base_sma_km=defn["orbit_params"]["sma_km"],
        count=defn["bg_debris_count"],
        include_j2=use_j2,
    )
    bg_objects = []
    for bg in bg_defs:
        r_bg, v_bg = propagate_orbit(bg["r0_km"], bg["v0_km_s"], t_grid, include_j2=use_j2)
        bg_objects.append(
            {
                "id": bg["id"],
                "name": bg["name"],
                "kind": bg["kind"],
                "positions_km": [[round(float(c), 3) for c in row] for row in r_bg],
                "velocities_km_s": [[round(float(c), 5) for c in row] for row in v_bg],
                "elements": eci_to_keplerian(bg["r0_km"], bg["v0_km_s"]),
            }
        )

    distances = np.linalg.norm(r_debris - r_target, axis=1)

    return {
        "scenario_id": defn["scenario_id"],
        "scenario_version": defn["scenario_version"],
        "name": defn["name"],
        "description": defn["description"],
        "epoch_utc": defn["epoch_utc"],
        "regime": defn["regime"],
        "seed": defn["seed"],
        "data_source": "SIMULATED_PHYSICS",
        "physics_model": "Two-Body + J2 Oblateness (DOP853)" if use_j2 else "Keplerian Two-Body (DOP853)",
        "include_j2": use_j2,
        "coordinate_frame": "ECI_J2000_KM_S",
        "units": {"distance": "km", "velocity": "km/s", "time": "s"},
        "time_seconds": [round(float(t), 2) for t in t_grid],
        "spacecraft": {
            "id": "SC-TARGET",
            "name": defn["spacecraft_name"],
            "r0_km": [round(float(x), 5) for x in pair["target_r0_km"]],
            "v0_km_s": [round(float(x), 6) for x in pair["target_v0_km_s"]],
            "positions_km": [[round(float(c), 3) for c in row] for row in r_target],
            "velocities_km_s": [[round(float(c), 5) for c in row] for row in v_target],
            "initial_elements": eci_to_keplerian(pair["target_r0_km"], pair["target_v0_km_s"]),
        },
        "primary_debris": {
            "id": "DEB-PRIMARY",
            "name": defn["primary_debris_name"],
            "r0_km": [round(float(x), 5) for x in pair["debris_r0_km"]],
            "v0_km_s": [round(float(x), 6) for x in pair["debris_v0_km_s"]],
            "positions_km": [[round(float(c), 3) for c in row] for row in r_debris],
            "velocities_km_s": [[round(float(c), 5) for c in row] for row in v_debris],
            "initial_elements": eci_to_keplerian(pair["debris_r0_km"], pair["debris_v0_km_s"]),
        },
        "background_debris": bg_objects,
        "separation_km": [round(float(d), 4) for d in distances],
        "closest_approach": closest,
        "simulated_risk_proxy": proxy,
        "default_constraints": defn["default_constraints"],
    }
