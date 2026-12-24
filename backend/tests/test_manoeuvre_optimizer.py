"""Unit tests for impulsive avoidance manoeuvre optimizer and explicit infeasibility reporting."""

from backend.app.optimization.manoeuvre_optimizer import optimize_avoidance_manoeuvre


def test_feasible_manoeuvre_improves_miss_distance():
    res = optimize_avoidance_manoeuvre("leo_sso_conjunction_v1")
    assert res["feasibility_status"] in ("OPTIMAL", "FEASIBLE")
    assert res["constraints_satisfied"] is True
    assert res["infeasibility_reason"] is None
    comp = res["comparison"]
    assert comp["optimized_miss_distance_km"] > comp["baseline_miss_distance_km"]
    assert comp["optimized_miss_distance_km"] >= res["constraints_used"]["min_safe_miss_distance_km"] - 1e-3
    assert 0.0 < comp["delta_v_mps"] <= res["constraints_used"]["max_dv_mps"] + 1e-3


def test_infeasible_constraints_explicitly_reported():
    # tight_budget_stress_test_v1 has max_dv=0.4 m/s and min_safe_miss_distance=8.0 km
    res = optimize_avoidance_manoeuvre(
        "tight_budget_stress_test_v1",
        constraints={
            "max_dv_mps": 0.15,
            "min_safe_miss_distance_km": 25.0,
            "max_orbit_deviation_km": 1.0,
            "min_burn_time_s": 1800.0,
            "max_burn_time_s": 2100.0,
        },
    )
    assert res["feasibility_status"] == "INFEASIBLE"
    assert res["constraints_satisfied"] is False
    assert res["infeasibility_reason"] is not None
    assert len(res["constraint_evaluation"]["violated_constraints"]) >= 1
