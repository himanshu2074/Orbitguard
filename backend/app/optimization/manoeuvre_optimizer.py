"""Impulsive manoeuvre simulator and SciPy optimizer with explicit infeasibility diagnostics."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from backend.app.optimization.candidate_generator import generate_candidate_burns
from backend.app.optimization.objective_function import (
    compute_objective_score,
    evaluate_constraints,
)
from backend.app.simulation.collision_detection import compute_simulated_risk_proxy
from backend.app.simulation.conjunction import compute_closest_approach
from backend.app.simulation.coordinate_transforms import rtn_to_eci_vector
from backend.app.simulation.orbital_mechanics import eci_to_keplerian
from backend.app.simulation.propagator import propagate_orbit
from backend.app.simulation.scenario_generator import run_simulation_scenario


def _simulate_impulsive_burn(
    t_grid: np.ndarray,
    r_target_base: np.ndarray,
    v_target_base: np.ndarray,
    r_debris: np.ndarray,
    v_debris: np.ndarray,
    burn_time_s: float,
    dv_rtn_km_s: np.ndarray,
    include_j2: bool,
) -> Dict[str, Any]:
    """Propagate spacecraft orbit with an impulsive burn applied at `burn_time_s`."""
    r0_t = r_target_base[0]
    v0_t = v_target_base[0]

    # Propagate exact target state to burn_time_s
    r_b, v_b = propagate_orbit(r0_t, v0_t, np.array([burn_time_s]), include_j2=include_j2)
    r_burn = r_b[0]
    v_pre_burn = v_b[0]

    dv_eci = rtn_to_eci_vector(dv_rtn_km_s, r_burn, v_pre_burn)
    v_post_burn = v_pre_burn + dv_eci

    # Construct trajectory across t_grid: pre-burn matches baseline, post-burn propagated from burn_time_s
    pre_mask = t_grid <= burn_time_s + 1e-9
    post_mask = ~pre_mask

    r_opt = np.copy(r_target_base)
    v_opt = np.copy(v_target_base)

    if np.any(post_mask):
        dt_post = t_grid[post_mask] - burn_time_s
        r_p, v_p = propagate_orbit(r_burn, v_post_burn, dt_post, include_j2=include_j2)
        r_opt[post_mask] = r_p
        v_opt[post_mask] = v_p

    closest = compute_closest_approach(
        t_grid, r_opt, v_opt, r_debris, v_debris, refine=True, include_j2=include_j2
    )
    proxy = compute_simulated_risk_proxy(
        closest["miss_distance_km"], closest["relative_speed_km_s"]
    )

    # Orbit deviation: RMS spatial separation after burn + semi-major axis change
    if np.any(post_mask):
        post_diffs = np.linalg.norm(r_opt[post_mask] - r_target_base[post_mask], axis=1)
        rms_dev_km = float(np.sqrt(np.mean(post_diffs ** 2)))
        max_dev_km = float(np.max(post_diffs))
    else:
        rms_dev_km, max_dev_km = 0.0, 0.0

    pre_elem = eci_to_keplerian(r_burn, v_pre_burn)
    post_elem = eci_to_keplerian(r_burn, v_post_burn)
    delta_sma_km = abs(post_elem["sma_km"] - pre_elem["sma_km"])

    return {
        "r_opt": r_opt,
        "v_opt": v_opt,
        "r_burn_km": r_burn,
        "dv_eci_km_s": dv_eci,
        "closest_approach": closest,
        "simulated_risk_proxy": proxy,
        "orbit_deviation_km": rms_dev_km,
        "max_orbit_deviation_km": max_dev_km,
        "delta_sma_km": delta_sma_km,
    }


def optimize_avoidance_manoeuvre(
    scenario_id: str,
    constraints: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    include_j2: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Run candidate screening + SciPy Nelder-Mead refinement for an avoidance manoeuvre.

    Always reports explicit feasibility status:
      - OPTIMAL: all constraints satisfied and SciPy refinement validated
      - FEASIBLE: all constraints satisfied
      - INFEASIBLE: no manoeuvre satisfies all constraints (diagnostic reasons provided)
    """
    sim = run_simulation_scenario(scenario_id, include_j2=include_j2)
    use_j2 = bool(sim["include_j2"])
    eff_constraints = {**sim["default_constraints"], **(constraints or {})}
    eff_weights = {
        "risk_weight": 0.55,
        "fuel_weight": 0.25,
        "deviation_weight": 0.20,
        **(weights or {}),
    }

    t_grid = np.array(sim["time_seconds"], dtype=np.float64)
    r_base = np.array(sim["spacecraft"]["positions_km"], dtype=np.float64)
    v_base = np.array(sim["spacecraft"]["velocities_km_s"], dtype=np.float64)
    r_deb = np.array(sim["primary_debris"]["positions_km"], dtype=np.float64)
    v_deb = np.array(sim["primary_debris"]["velocities_km_s"], dtype=np.float64)

    baseline_closest = sim["closest_approach"]
    baseline_tca_s = float(baseline_closest["tca_seconds"])
    baseline_miss_km = float(baseline_closest["miss_distance_km"])
    baseline_proxy = float(sim["simulated_risk_proxy"]["proxy_score"])

    candidates = generate_candidate_burns(
        max_dv_mps=float(eff_constraints["max_dv_mps"]),
        min_burn_time_s=float(eff_constraints["min_burn_time_s"]),
        max_burn_time_s=float(eff_constraints["max_burn_time_s"]),
        baseline_tca_s=baseline_tca_s,
    )

    evaluated_rows: List[Dict[str, Any]] = []
    best_feasible: Optional[Dict[str, Any]] = None
    best_overall: Optional[Dict[str, Any]] = None

    for cand in candidates:
        sim_res = _simulate_impulsive_burn(
            t_grid=t_grid,
            r_target_base=r_base,
            v_target_base=v_base,
            r_debris=r_deb,
            v_debris=v_deb,
            burn_time_s=float(cand["burn_time_s"]),
            dv_rtn_km_s=cand["dv_rtn_km_s"],
            include_j2=use_j2,
        )
        miss_km = float(sim_res["closest_approach"]["miss_distance_km"])
        dev_km = float(sim_res["orbit_deviation_km"])
        dv_mps = float(cand["dv_mps"])
        proxy_score = float(sim_res["simulated_risk_proxy"]["proxy_score"])

        c_eval = evaluate_constraints(
            dv_mps=dv_mps,
            miss_distance_km=miss_km,
            orbit_deviation_km=dev_km,
            burn_time_s=float(cand["burn_time_s"]),
            baseline_tca_s=baseline_tca_s,
            constraints=eff_constraints,
        )
        obj = compute_objective_score(
            baseline_proxy_score=baseline_proxy,
            new_proxy_score=proxy_score,
            new_miss_km=miss_km,
            dv_mps=dv_mps,
            orbit_deviation_km=dev_km,
            constraints=eff_constraints,
            weights=eff_weights,
        )

        record = {
            "candidate_id": cand["candidate_id"],
            "burn_time_s": cand["burn_time_s"],
            "direction_label": cand["direction_label"],
            "dv_mps": dv_mps,
            "dv_rtn_km_s": cand["dv_rtn_km_s"],
            "new_miss_distance_km": round(miss_km, 4),
            "orbit_deviation_km": round(dev_km, 4),
            "delta_sma_km": round(float(sim_res["delta_sma_km"]), 4),
            "proxy_score": round(proxy_score, 4),
            "objective_score": round(obj, 5),
            "feasible": c_eval["all_satisfied"],
            "violated_constraints": c_eval["violated_constraints"],
            "constraint_eval": c_eval,
            "sim_res": sim_res,
        }
        evaluated_rows.append(record)

        if best_overall is None or obj < best_overall["objective_score"]:
            best_overall = record
        if record["feasible"] and (best_feasible is None or obj < best_feasible["objective_score"]):
            best_feasible = record

    # SciPy Nelder-Mead local refinement seeded from best feasible (or best overall) candidate
    seed_rec = best_feasible if best_feasible is not None else best_overall
    assert seed_rec is not None

    min_t = max(10.0, float(eff_constraints["min_burn_time_s"]))
    max_t = min(float(eff_constraints["max_burn_time_s"]), baseline_tca_s - 30.0)
    if max_t <= min_t:
        max_t = min_t + 10.0

    def _scipy_objective(vec: np.ndarray) -> float:
        t_b = float(np.clip(vec[0], min_t, max_t))
        dv_rtn = np.array([vec[1], vec[2], vec[3]], dtype=np.float64)
        dv_mps_loc = float(np.linalg.norm(dv_rtn) * 1000.0)
        if dv_mps_loc > float(eff_constraints["max_dv_mps"]) * 1.5:
            return 1000.0 + dv_mps_loc
        s_res = _simulate_impulsive_burn(
            t_grid, r_base, v_base, r_deb, v_deb, t_b, dv_rtn, include_j2=use_j2
        )
        return compute_objective_score(
            baseline_proxy_score=baseline_proxy,
            new_proxy_score=float(s_res["simulated_risk_proxy"]["proxy_score"]),
            new_miss_km=float(s_res["closest_approach"]["miss_distance_km"]),
            dv_mps=dv_mps_loc,
            orbit_deviation_km=float(s_res["orbit_deviation_km"]),
            constraints=eff_constraints,
            weights=eff_weights,
        )

    x0 = np.array(
        [
            float(seed_rec["burn_time_s"]),
            float(seed_rec["dv_rtn_km_s"][0]),
            float(seed_rec["dv_rtn_km_s"][1]),
            float(seed_rec["dv_rtn_km_s"][2]),
        ],
        dtype=np.float64,
    )
    opt_res = minimize(_scipy_objective, x0, method="Nelder-Mead", options={"maxiter": 45, "xatol": 1e-3, "fatol": 1e-4})

    t_ref = float(np.clip(opt_res.x[0], min_t, max_t))
    dv_rtn_ref = np.array([opt_res.x[1], opt_res.x[2], opt_res.x[3]], dtype=np.float64)
    dv_mps_ref = float(np.linalg.norm(dv_rtn_ref) * 1000.0)
    ref_sim = _simulate_impulsive_burn(t_grid, r_base, v_base, r_deb, v_deb, t_ref, dv_rtn_ref, include_j2=use_j2)
    ref_miss = float(ref_sim["closest_approach"]["miss_distance_km"])
    ref_dev = float(ref_sim["orbit_deviation_km"])
    ref_proxy = float(ref_sim["simulated_risk_proxy"]["proxy_score"])
    ref_c_eval = evaluate_constraints(
        dv_mps=dv_mps_ref,
        miss_distance_km=ref_miss,
        orbit_deviation_km=ref_dev,
        burn_time_s=t_ref,
        baseline_tca_s=baseline_tca_s,
        constraints=eff_constraints,
    )
    ref_obj = compute_objective_score(
        baseline_proxy_score=baseline_proxy,
        new_proxy_score=ref_proxy,
        new_miss_km=ref_miss,
        dv_mps=dv_mps_ref,
        orbit_deviation_km=ref_dev,
        constraints=eff_constraints,
        weights=eff_weights,
    )

    # Choose refined solution if feasible and better, else fallback to best feasible or best diagnostic
    if ref_c_eval["all_satisfied"] and (best_feasible is None or ref_obj <= best_feasible["objective_score"]):
        chosen = {
            "candidate_id": "SCIPY-REFINED",
            "burn_time_s": round(t_ref, 2),
            "direction_label": "SciPy Optimized RTN Vector",
            "dv_mps": round(dv_mps_ref, 4),
            "dv_rtn_km_s": dv_rtn_ref,
            "new_miss_distance_km": round(ref_miss, 4),
            "orbit_deviation_km": round(ref_dev, 4),
            "delta_sma_km": round(float(ref_sim["delta_sma_km"]), 4),
            "proxy_score": round(ref_proxy, 4),
            "objective_score": round(ref_obj, 5),
            "feasible": True,
            "violated_constraints": [],
            "constraint_eval": ref_c_eval,
            "sim_res": ref_sim,
        }
        feasibility_status = "OPTIMAL"
        infeasibility_reason = None
    elif best_feasible is not None:
        chosen = best_feasible
        feasibility_status = "FEASIBLE"
        infeasibility_reason = None
    else:
        # Neither refined nor grid satisfied all constraints -> explicit INFEASIBLE
        chosen = (
            {
                "candidate_id": "DIAGNOSTIC-CLOSEST",
                "burn_time_s": round(t_ref, 2),
                "direction_label": "Closest Diagnostic Burn (Infeasible)",
                "dv_mps": round(dv_mps_ref, 4),
                "dv_rtn_km_s": dv_rtn_ref,
                "new_miss_distance_km": round(ref_miss, 4),
                "orbit_deviation_km": round(ref_dev, 4),
                "delta_sma_km": round(float(ref_sim["delta_sma_km"]), 4),
                "proxy_score": round(ref_proxy, 4),
                "objective_score": round(ref_obj, 5),
                "feasible": False,
                "violated_constraints": ref_c_eval["violated_constraints"],
                "constraint_eval": ref_c_eval,
                "sim_res": ref_sim,
            }
            if ref_obj <= best_overall["objective_score"]
            else best_overall
        )
        feasibility_status = "INFEASIBLE"
        violated_list = chosen["violated_constraints"]
        reasons = []
        checks = chosen["constraint_eval"]["checks"]
        for vkey in violated_list:
            c = checks[vkey]
            reasons.append(f"{vkey} (actual {c['actual']} {c['unit']} vs limit {c['limit']} {c['unit']})")
        infeasibility_reason = (
            "No candidate manoeuvre satisfied all configured operational constraints. "
            f"Closest diagnostic candidate violated: {'; '.join(reasons)}."
        )

    # Re-run final chosen trajectory with sub-step TCA refinement for exact miss distance
    chosen_sim = chosen["sim_res"]
    refined_closest = compute_closest_approach(
        t_grid,
        chosen_sim["r_opt"],
        chosen_sim["v_opt"],
        r_deb,
        v_deb,
        refine=True,
        include_j2=use_j2,
    )
    chosen_miss_exact = float(refined_closest["miss_distance_km"])

    candidate_table = [
        {
            "candidate_id": r["candidate_id"],
            "burn_time_s": r["burn_time_s"],
            "direction_label": r["direction_label"],
            "dv_mps": r["dv_mps"],
            "new_miss_distance_km": r["new_miss_distance_km"],
            "orbit_deviation_km": r["orbit_deviation_km"],
            "objective_score": r["objective_score"],
            "feasible": r["feasible"],
            "violated_constraints": r["violated_constraints"],
        }
        for r in sorted(evaluated_rows, key=lambda x: x["objective_score"])[:12]
    ]

    return {
        "scenario_id": scenario_id,
        "scenario_name": sim["name"],
        "data_source": "SIMULATED_PHYSICS",
        "feasibility_status": feasibility_status,
        "constraints_satisfied": bool(chosen["feasible"]),
        "infeasibility_reason": infeasibility_reason,
        "constraints_used": eff_constraints,
        "weights_used": eff_weights,
        "constraint_evaluation": chosen["constraint_eval"],
        "selected_manoeuvre": {
            "candidate_id": chosen["candidate_id"],
            "burn_time_s": chosen["burn_time_s"],
            "direction_label": chosen["direction_label"],
            "dv_mps": chosen["dv_mps"],
            "dv_rtn_mps": [round(float(x * 1000.0), 4) for x in chosen["dv_rtn_km_s"]],
            "dv_eci_km_s": [round(float(x), 6) for x in chosen_sim["dv_eci_km_s"]],
            "burn_position_km": [round(float(x), 3) for x in chosen_sim["r_burn_km"]],
        },
        "comparison": {
            "baseline_miss_distance_km": round(baseline_miss_km, 4),
            "optimized_miss_distance_km": round(chosen_miss_exact, 4),
            "miss_distance_gain_km": round(chosen_miss_exact - baseline_miss_km, 4),
            "baseline_tca_s": round(baseline_tca_s, 2),
            "optimized_tca_s": refined_closest["tca_seconds"],
            "delta_v_mps": chosen["dv_mps"],
            "orbit_deviation_km": chosen["orbit_deviation_km"],
            "delta_sma_km": chosen["delta_sma_km"],
            "baseline_proxy_score": round(baseline_proxy, 4),
            "optimized_proxy_score": chosen["proxy_score"],
            "status_label": (
                "Optimized (Feasible)"
                if feasibility_status in ("OPTIMAL", "FEASIBLE")
                else "Infeasible — Constraints Violated"
            ),
        },
        "optimized_positions_km": [[round(float(c), 3) for c in row] for row in chosen_sim["r_opt"]],
        "optimized_velocities_km_s": [[round(float(c), 5) for c in row] for row in chosen_sim["v_opt"]],
        "optimized_closest_approach": refined_closest,
        "candidate_summary": candidate_table,
        "total_candidates_evaluated": len(evaluated_rows),
        "simulation": sim,
        "disclaimers": [
            "Decision-support prototype only — NOT suitable for operational spacecraft flight safety.",
            "Minimizing geometric miss distance or proxy risk alone does not establish operational safety without full covariance & mission constraints.",
        ],
    }
