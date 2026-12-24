"""Avoidance manoeuvre optimization routes with explicit feasibility and SQLite history."""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import get_connection, record_activity
from backend.app.optimization.manoeuvre_optimizer import optimize_avoidance_manoeuvre
from backend.app.schemas.simulation import ManoeuvreOptimizeRequest

router = APIRouter(prefix="/api/manoeuvres", tags=["manoeuvres"])


@router.post("/optimize")
def optimize_manoeuvre(
    req: ManoeuvreOptimizeRequest,
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Generate and optimize impulsive avoidance manoeuvres with explicit constraint reporting."""
    constraints_dict = (
        {k: v for k, v in req.constraints.model_dump().items() if v is not None}
        if req.constraints
        else None
    )
    weights_dict = req.weights.model_dump() if req.weights else None

    try:
        result = optimize_avoidance_manoeuvre(
            scenario_id=req.scenario_id,
            constraints=constraints_dict,
            weights=weights_dict,
            include_j2=req.include_j2,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    comp = result["comparison"]
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            """
            INSERT INTO manoeuvre_runs (
                scenario_id, feasibility_status, baseline_miss_km, optimized_miss_km,
                delta_v_mps, orbit_deviation_km, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.scenario_id,
                result["feasibility_status"],
                comp["baseline_miss_distance_km"],
                comp["optimized_miss_distance_km"],
                comp["delta_v_mps"],
                comp["orbit_deviation_km"],
                json.dumps(
                    {
                        "selected_manoeuvre": result["selected_manoeuvre"],
                        "infeasibility_reason": result["infeasibility_reason"],
                    }
                ),
                now,
            ),
        )

    record_activity(
        settings.sqlite_db_path,
        action_type="AVOIDANCE_OPTIMIZATION",
        summary=(
            f"{result['feasibility_status']} burn for {req.scenario_id}: "
            f"Δv={comp['delta_v_mps']:.3f} m/s, miss {comp['baseline_miss_distance_km']:.3f} -> "
            f"{comp['optimized_miss_distance_km']:.3f} km."
        ),
        metadata={"scenario_id": req.scenario_id, "status": result["feasibility_status"]},
    )
    return result


@router.get("/{scenario_id}")
def get_manoeuvre_history(
    scenario_id: str,
    limit: int = 10,
    settings: Settings = Depends(get_settings),
) -> List[Dict[str, Any]]:
    bounded = max(1, min(limit, 50))
    with get_connection(settings.sqlite_db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM manoeuvre_runs WHERE scenario_id = ? ORDER BY id DESC LIMIT ?",
            (scenario_id, bounded),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "scenario_id": row["scenario_id"],
            "feasibility_status": row["feasibility_status"],
            "baseline_miss_km": row["baseline_miss_km"],
            "optimized_miss_km": row["optimized_miss_km"],
            "delta_v_mps": row["delta_v_mps"],
            "orbit_deviation_km": row["orbit_deviation_km"],
            "details": json.loads(row["details_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
