"""Unit tests for two-body + J2 orbital mechanics, coordinate transforms, SGP4, and scenarios."""

from datetime import datetime, timezone
import numpy as np
import pytest

from backend.app.simulation.conjunction import compute_closest_approach
from backend.app.simulation.coordinate_transforms import (
    ecef_to_eci,
    eci_to_ecef,
    eci_to_rtn_vector,
    relative_state_rtn,
    rtn_to_eci_vector,
)
from backend.app.simulation.orbital_mechanics import (
    MU_EARTH,
    eci_to_keplerian,
    keplerian_to_eci,
    orbital_period_seconds,
    specific_angular_momentum,
    specific_mechanical_energy,
)
from backend.app.simulation.propagator import propagate_orbit, propagate_sgp4_tle
from backend.app.simulation.scenario_generator import run_simulation_scenario


def test_keplerian_eci_round_trip_and_conservation():
    r0, v0 = keplerian_to_eci(7100.0, 0.015, 53.0, 40.0, 25.0, 60.0)
    elems = eci_to_keplerian(r0, v0)
    assert elems["sma_km"] == pytest.approx(7100.0, rel=1e-4)
    assert elems["eccentricity"] == pytest.approx(0.015, abs=1e-4)
    assert elems["inclination_deg"] == pytest.approx(53.0, abs=1e-3)

    period = orbital_period_seconds(7100.0)
    t_eval = np.linspace(0.0, period, 60)
    r_arr, v_arr = propagate_orbit(r0, v0, t_eval, include_j2=False)

    e0 = specific_mechanical_energy(r0, v0, MU_EARTH)
    e_end = specific_mechanical_energy(r_arr[-1], v_arr[-1], MU_EARTH)
    assert e_end == pytest.approx(e0, rel=1e-7)

    h0 = specific_angular_momentum(r0, v0)
    h_end = specific_angular_momentum(r_arr[-1], v_arr[-1])
    assert np.allclose(h_end, h0, rtol=1e-6)
    # After 1 full period, returns to initial position
    assert np.linalg.norm(r_arr[-1] - r0) < 0.05


def test_coordinate_transforms_round_trip():
    r0, v0 = keplerian_to_eci(6900.0, 0.002, 97.5, 10.0, 30.0, 45.0)
    vec_rtn = np.array([0.001, -0.002, 0.0005])
    vec_eci = rtn_to_eci_vector(vec_rtn, r0, v0)
    back_rtn = eci_to_rtn_vector(vec_eci, r0, v0)
    assert np.allclose(back_rtn, vec_rtn, atol=1e-12)

    r_ecef = eci_to_ecef(r0, 1234.0)
    r_back = ecef_to_eci(r_ecef, 1234.0)
    assert np.allclose(r_back, r0, atol=1e-9)

    rel_p, rel_v = relative_state_rtn(r0, v0, r0 + vec_eci, v0)
    assert np.allclose(rel_p, vec_rtn, atol=1e-12)
    assert np.allclose(rel_v, np.zeros(3), atol=1e-12)


def test_scenario_determinism_and_closest_approach():
    s1 = run_simulation_scenario("leo_sso_conjunction_v1")
    s2 = run_simulation_scenario("leo_sso_conjunction_v1")
    assert s1["closest_approach"]["miss_distance_km"] == s2["closest_approach"]["miss_distance_km"]
    assert s1["closest_approach"]["miss_distance_km"] < 1.0
    assert s1["data_source"] == "SIMULATED_PHYSICS"


def test_sgp4_tle_propagator():
    # ISS-like sample TLE format check
    l1 = "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9005"
    l2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
    out = propagate_sgp4_tle(l1, l2, datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc), np.array([0.0, 60.0]))
    assert out["propagation_model"] == "SGP4_TLE"
    assert out["positions_km"].shape == (2, 3)
