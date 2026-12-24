"""Health, system status, and mission activity routes."""

import json
import sqlite3
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import (
    get_connection,
    get_overview_counts,
    list_activities,
    record_activity,
)
from backend.app.schemas.common import (
    ActivityCreateRequest,
    ActivityItem,
    DatasetStatus,
    HealthResponse,
    ModelAvailability,
)

router = APIRouter(prefix="/api", tags=["health"])


def _inspect_model_registry(models_dir: Path) -> ModelAvailability:
    """Inspect active versioned model bundles on disk without loading weights."""
    availability = {}
    active_models = []
    for family in ("xgboost", "lstm", "transformer"):
        active_file = models_dir / family / "active.json"
        if active_file.exists():
            try:
                meta = json.loads(active_file.read_text(encoding="utf-8"))
                availability[family] = True
                active_models.append(meta)
            except (OSError, json.JSONDecodeError):
                availability[family] = False
        else:
            availability[family] = False

    return ModelAvailability(
        xgboost_available=availability.get("xgboost", False),
        lstm_available=availability.get("lstm", False),
        transformer_available=availability.get("transformer", False),
        active_models=active_models,
    )


def _inspect_event_index(db_path: Path) -> dict:
    """Read cached dataset event summary if the Phase 2 SQLite event index exists."""
    info = {
        "index_built": False,
        "total_train_events": None,
        "total_test_events": None,
        "high_risk_train_events": None,
    }
    if not db_path.exists():
        return info
    try:
        with get_connection(db_path) as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='esa_events'"
            ).fetchone()
            if not tbl:
                return info
            info["index_built"] = True
            info["total_train_events"] = conn.execute(
                "SELECT COUNT(*) FROM esa_events WHERE partition = 'train'"
            ).fetchone()[0]
            info["total_test_events"] = conn.execute(
                "SELECT COUNT(*) FROM esa_events WHERE partition = 'test'"
            ).fetchone()[0]
            info["high_risk_train_events"] = conn.execute(
                "SELECT COUNT(*) FROM esa_events WHERE partition = 'train' AND final_risk >= ?",
                (get_settings().risk_threshold_high,),
            ).fetchone()[0]
    except sqlite3.Error:
        pass
    return info


@router.get("/health", response_model=HealthResponse)
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return real-time operational status of backend, datasets, models, and simulation."""
    train_csv = settings.train_csv_path
    test_csv = settings.test_csv_path
    train_exists = train_csv.is_file()
    test_exists = test_csv.is_file()

    index_info = _inspect_event_index(settings.sqlite_db_path)
    dataset_status = DatasetStatus(
        canonical_dir=str(settings.raw_data_path),
        train_csv_available=train_exists,
        test_csv_available=test_exists,
        train_size_bytes=train_csv.stat().st_size if train_exists else 0,
        test_size_bytes=test_csv.stat().st_size if test_exists else 0,
        **index_info,
    )

    models_status = _inspect_model_registry(settings.models_path)
    counts = get_overview_counts(settings.sqlite_db_path)
    activities = [ActivityItem(**item) for item in list_activities(settings.sqlite_db_path, limit=12)]

    # Check if simulation engine dependencies (scipy, numpy) are importable
    sim_ready = False
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        sim_ready = True
    except ImportError:
        sim_ready = False

    return HealthResponse(
        status="nominal" if (train_exists and test_exists and sim_ready) else "degraded",
        app_name=settings.app_name,
        app_version=settings.app_version,
        feature_schema_version=settings.feature_schema_version,
        backend_online=True,
        sqlite_ready=settings.sqlite_db_path.exists(),
        simulation_engine_ready=sim_ready,
        dataset=dataset_status,
        models=models_status,
        metrics={
            "simulated_scenarios_available": 4,
            "predictions_recorded": counts["predictions_recorded"],
            "avoidance_runs_completed": counts["avoidance_runs_completed"],
            "activities_logged": counts["activities_logged"],
            "risk_thresholds": {
                "moderate": settings.risk_threshold_moderate,
                "high": settings.risk_threshold_high,
                "critical": settings.risk_threshold_critical,
            },
        },
        recent_activity=activities,
        disclaimers=[
            "ESA CDM 'risk' is an ESA-derived log10 collision probability estimate (floored at -30.0), not an observed real-world collision outcome.",
            "Configured risk thresholds (Moderate >= -6.0, High >= -5.0, Critical >= -4.0) are prototype operational bands, not official NASA or ESA thresholds.",
            "Orbital simulation and manoeuvre optimization are decision-support prototypes using simulated physics scenarios, not operational flight-safety telemetry.",
        ],
    )


@router.get("/activity", response_model=List[ActivityItem])
def get_activity(limit: int = 20, settings: Settings = Depends(get_settings)) -> List[ActivityItem]:
    """Retrieve recent mission-control operational activity."""
    bounded = max(1, min(limit, 100))
    return [ActivityItem(**item) for item in list_activities(settings.sqlite_db_path, limit=bounded)]


@router.post("/activity", response_model=ActivityItem, status_code=201)
def create_activity(
    payload: ActivityCreateRequest,
    settings: Settings = Depends(get_settings),
) -> ActivityItem:
    """Log an operator action (e.g., scenario selection or event inspection)."""
    try:
        item = record_activity(
            settings.sqlite_db_path,
            action_type=payload.action_type,
            summary=payload.summary,
            metadata=payload.metadata,
        )
        return ActivityItem(**item)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Failed to persist activity entry.") from exc
