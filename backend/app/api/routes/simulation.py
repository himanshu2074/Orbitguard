"""Orbital simulation API routes for deterministic scenarios and ESA encounter geometry."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import record_activity
from backend.app.data.loader import load_single_event_rows
from backend.app.schemas.simulation import SimulationRunRequest
from backend.app.simulation.scenario_generator import (
    list_scenario_summaries,
    run_simulation_scenario,
)

router = APIRouter(prefix="/api/simulation", tags=["simulation"])


@router.get("/scenarios")
def get_scenarios() -> List[Dict[str, Any]]:
    """List reproducible simulated orbital conjunction scenarios."""
    return list_scenario_summaries()


@router.post("/run")
def run_simulation(
    req: SimulationRunRequest,
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Propagate a reproducible simulated orbital scenario with two-body or J2 dynamics."""
    try:
        result = run_simulation_scenario(
            scenario_id=req.scenario_id,
            include_j2=req.include_j2,
            duration_seconds=req.duration_seconds,
            dt_seconds=req.dt_seconds,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    record_activity(
        settings.sqlite_db_path,
        action_type="SIMULATION_RUN",
        summary=f"Propagated scenario '{req.scenario_id}' (J2={result['include_j2']}, min miss={result['closest_approach']['miss_distance_km']:.3f} km).",
        metadata={"scenario_id": req.scenario_id, "include_j2": result["include_j2"]},
    )
    return result


@router.get("/esa-encounter/{event_uid}")
def get_esa_encounter_geometry(
    event_uid: str,
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """
    Return encounter-focused RTN relative geometry from an ESA CDM event.
    Clearly separated from full Earth-centered simulated scenarios because ESA CSVs
    do not contain absolute spacecraft ECI state vectors or spacecraft identities.
    """
    df = load_single_event_rows(event_uid, settings.train_csv_path, settings.test_csv_path)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"ESA event '{event_uid}' not found.")

    cols = [
        "time_to_tca",
        "risk",
        "miss_distance",
        "relative_speed",
        "relative_position_r",
        "relative_position_t",
        "relative_position_n",
        "relative_velocity_r",
        "relative_velocity_t",
        "relative_velocity_n",
        "t_sigma_r",
        "t_sigma_t",
        "t_sigma_n",
        "c_sigma_r",
        "c_sigma_t",
        "c_sigma_n",
        "c_object_type",
    ]
    present = [c for c in cols if c in df.columns]
    clean = df[present].where(df[present].notna(), None)
    return {
        "event_uid": event_uid,
        "data_source": "ESA_HISTORICAL_CDM",
        "frame": "LOCAL_RTN_RELATIVE_METERS",
        "cdms": clean.to_dict(orient="records"),
        "disclaimer": (
            "ESA CDM relative RTN positions (meters) around TCA only; full absolute ECI trajectories "
            "cannot be reconstructed because ESA datasets anonymize absolute orbital elements and epoch."
        ),
    }
