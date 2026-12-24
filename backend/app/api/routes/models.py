"""Versioned ML model listing, status, background training, and evaluation routes."""

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import get_connection, record_activity
from backend.app.ml.model_registry import SUPPORTED_MODEL_FAMILIES, ModelRegistry
from backend.app.ml.training_pipeline import run_full_training_pipeline
from backend.app.schemas.ml import TrainModelsRequest

router = APIRouter(prefix="/api", tags=["models"])


def _run_training_job(job_id: str, req: TrainModelsRequest, settings: Settings) -> None:
    now = datetime.now(timezone.utc).isoformat()
    try:
        with get_connection(settings.sqlite_db_path) as conn:
            conn.execute(
                "UPDATE training_jobs SET status = ?, progress_message = ? WHERE job_id = ?",
                ("running", f"Training {', '.join(req.models)} on event-grouped split...", job_id),
            )
        run_full_training_pipeline(
            settings=settings,
            models_to_train=tuple(req.models),
            seed=req.seed,
            epochs=req.epochs,
        )
        finished = datetime.now(timezone.utc).isoformat()
        with get_connection(settings.sqlite_db_path) as conn:
            conn.execute(
                "UPDATE training_jobs SET status = ?, progress_message = ?, finished_at = ? WHERE job_id = ?",
                ("completed", "All requested models trained and evaluated.", finished, job_id),
            )
        record_activity(
            settings.sqlite_db_path,
            action_type="MODEL_TRAINING_COMPLETE",
            summary=f"Completed training for {', '.join(req.models)} (job {job_id[:8]}).",
            metadata={"job_id": job_id, "models": req.models},
        )
    except Exception as exc:
        finished = datetime.now(timezone.utc).isoformat()
        with get_connection(settings.sqlite_db_path) as conn:
            conn.execute(
                "UPDATE training_jobs SET status = ?, error_message = ?, finished_at = ? WHERE job_id = ?",
                ("failed", str(exc)[:400], finished, job_id),
            )
        record_activity(
            settings.sqlite_db_path,
            action_type="MODEL_TRAINING_FAILED",
            summary=f"Background training job {job_id[:8]} failed.",
            metadata={"job_id": job_id, "error": str(exc)[:200]},
        )


@router.get("/models")
def list_models(settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    registry = ModelRegistry(settings.models_path, expected_schema_version=settings.feature_schema_version)
    return {
        "feature_schema_version": settings.feature_schema_version,
        "models": registry.list_models(),
    }


@router.get("/models/{model_name}/status")
def get_model_status(model_name: str, settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    if model_name not in SUPPORTED_MODEL_FAMILIES:
        raise HTTPException(status_code=404, detail=f"Unknown model family '{model_name}'.")
    registry = ModelRegistry(settings.models_path, expected_schema_version=settings.feature_schema_version)
    meta = registry.get_active_metadata(model_name)
    if meta is None:
        return {
            "model_name": model_name,
            "available": False,
            "message": f"Model '{model_name}' has not been trained yet. Train models first.",
            "feature_schema_version": settings.feature_schema_version,
        }
    return {
        "model_name": model_name,
        "available": True,
        "model_version": meta.get("model_version"),
        "feature_schema_version": meta.get("feature_schema_version"),
        "metadata": meta,
    }


@router.post("/models/train", status_code=202)
def trigger_model_training(
    req: TrainModelsRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Start non-blocking background model training and return a trackable job ID."""
    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            """
            INSERT INTO training_jobs (job_id, status, models_requested, progress_message, started_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (job_id, "queued", json.dumps(req.models), "Training job queued.", now),
        )
    background_tasks.add_task(_run_training_job, job_id, req, settings)
    record_activity(
        settings.sqlite_db_path,
        action_type="MODEL_TRAINING_STARTED",
        summary=f"Queued training job for {', '.join(req.models)}.",
        metadata={"job_id": job_id},
    )
    return {"job_id": job_id, "status": "queued", "models": req.models}


@router.get("/models/train/{job_id}")
def get_training_job_status(job_id: str, settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    with get_connection(settings.sqlite_db_path) as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    return {
        "job_id": row["job_id"],
        "status": row["status"],
        "models_requested": json.loads(row["models_requested"]),
        "progress_message": row["progress_message"],
        "error_message": row["error_message"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


@router.get("/performance/summary")
def get_performance_summary(settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    """Return real saved event-level evaluation summary across trained models."""
    summary_path = settings.results_path / "evaluation_summary.json"
    if not summary_path.is_file():
        return {
            "available": False,
            "message": "No model evaluation results found yet. Train models to generate real evaluation metrics.",
            "models": {},
        }
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {"available": True, **data}


@router.get("/performance/{model_name}")
def get_model_performance(model_name: str, settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    if model_name not in SUPPORTED_MODEL_FAMILIES:
        raise HTTPException(status_code=404, detail=f"Unknown model family '{model_name}'.")
    summary_path = settings.results_path / "evaluation_summary.json"
    if not summary_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Evaluation summary unavailable. Models must be trained first.",
        )
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    model_data = data.get("models", {}).get(model_name)
    if not model_data:
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation results for '{model_name}' not found. Train '{model_name}' first.",
        )
    return {"available": True, "model_name": model_name, **model_data}
