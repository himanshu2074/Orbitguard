"""Transparent multi-criteria objective function and constraint evaluator for avoidance burns."""

from typing import Any, Dict


def evaluate_constraints(
    dv_mps: float,
    miss_distance_km: float,
    orbit_deviation_km: float,
    burn_time_s: float,
    baseline_tca_s: float,
    constraints: Dict[str, float],
) -> Dict[str, Any]:
    """Evaluate all operational feasibility constraints and return per-constraint margins."""
    max_dv = float(constraints["max_dv_mps"])
    min_miss = float(constraints["min_safe_miss_distance_km"])
    max_dev = float(constraints["max_orbit_deviation_km"])
    min_t = float(constraints["min_burn_time_s"])
    max_t = float(constraints["max_burn_time_s"])

    checks = {
        "fuel_cap": {
            "satisfied": dv_mps <= max_dv + 1e-6,
            "actual": round(dv_mps, 4),
            "limit": max_dv,
            "unit": "m/s",
            "margin": round(max_dv - dv_mps, 4),
        },
        "minimum_miss_distance": {
            "satisfied": miss_distance_km >= min_miss - 1e-6,
            "actual": round(miss_distance_km, 4),
            "limit": min_miss,
            "unit": "km",
            "margin": round(miss_distance_km - min_miss, 4),
        },
        "orbit_deviation_limit": {
            "satisfied": orbit_deviation_km <= max_dev + 1e-6,
            "actual": round(orbit_deviation_km, 4),
            "limit": max_dev,
            "unit": "km",
            "margin": round(max_dev - orbit_deviation_km, 4),
        },
        "burn_window": {
            "satisfied": (min_t - 1e-6 <= burn_time_s <= min(max_t, baseline_tca_s - 15.0) + 1e-6),
            "actual": round(burn_time_s, 2),
            "limit": round(min(max_t, baseline_tca_s - 15.0), 2),
            "unit": "s",
            "margin": round(min(max_t, baseline_tca_s - 15.0) - burn_time_s, 2),
        },
    }

    violated = [k for k, v in checks.items() if not v["satisfied"]]
    return {
        "all_satisfied": len(violated) == 0,
        "violated_constraints": violated,
        "checks": checks,
    }


def compute_objective_score(
    baseline_proxy_score: float,
    new_proxy_score: float,
    new_miss_km: float,
    dv_mps: float,
    orbit_deviation_km: float,
    constraints: Dict[str, float],
    weights: Dict[str, float],
) -> float:
    """
    Lower is better. Balances:
      - w_risk * (normalized risk proxy / miss-distance deficit)
      - w_fuel * (dv_mps / max_dv_mps)
      - w_deviation * (orbit_deviation_km / max_orbit_deviation_km)
      - smooth feasibility penalty when constraints are violated.
    """
    w_risk = float(weights.get("risk_weight", 0.55))
    w_fuel = float(weights.get("fuel_weight", 0.25))
    w_dev = float(weights.get("deviation_weight", 0.20))

    max_dv = max(0.1, float(constraints["max_dv_mps"]))
    min_miss = max(0.5, float(constraints["min_safe_miss_distance_km"]))
    max_dev = max(0.5, float(constraints["max_orbit_deviation_km"]))

    # Risk proxy term: reward reduction in proxy score & meeting safe separation
    proxy_norm = (new_proxy_score + 30.0) / 30.0
    baseline_norm = max(1e-3, (baseline_proxy_score + 30.0) / 30.0)
    risk_ratio = proxy_norm / baseline_norm
    miss_deficit = max(0.0, (min_miss - new_miss_km) / min_miss)

    fuel_term = dv_mps / max_dv
    dev_term = orbit_deviation_km / max_dev

    penalty = 0.0
    if new_miss_km < min_miss:
        penalty += 10.0 * ((min_miss - new_miss_km) / min_miss) ** 2 + 2.0 * miss_deficit
    if dv_mps > max_dv:
        penalty += 12.0 * ((dv_mps - max_dv) / max_dv) ** 2 + 2.0
    if orbit_deviation_km > max_dev:
        penalty += 8.0 * ((orbit_deviation_km - max_dev) / max_dev) ** 2 + 1.5

    return float(w_risk * risk_ratio + w_fuel * fuel_term + w_dev * dev_term + penalty)
