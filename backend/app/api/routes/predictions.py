"""Inference and prediction history routes for ESA conjunction events."""

import json
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import get_connection, record_activity
from backend.app.data.loader import load_single_event_rows
from backend.app.ml.inference import predict_for_event
from backend.app.ml.model_registry import (
    ModelNotTrainedError,
    ModelRegistry,
    SchemaCompatibilityError,
)
from backend.app.schemas.ml import PredictionRequest

router = APIRouter(prefix="/api/predictions", tags=["predictions"])


@router.post("")
def run_prediction(
    req: PredictionRequest,
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Generate a horizon-aware conjunction risk prediction using a trained model bundle."""
    event_df = load_single_event_rows(
        req.event_uid, settings.train_csv_path, settings.test_csv_path
    )
    if event_df is None or event_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Event '{req.event_uid}' not found in canonical ESA datasets.",
        )

    registry = ModelRegistry(
        settings.models_path, expected_schema_version=settings.feature_schema_version
    )
    try:
        result = predict_for_event(
            event_df=event_df,
            event_uid=req.event_uid,
            model_name=req.model_name,
            registry=registry,
            horizon_days=req.horizon_days,
            model_version=req.model_version,
            thresholds={
                "moderate": settings.risk_threshold_moderate,
                "high": settings.risk_threshold_high,
                "critical": settings.risk_threshold_critical,
            },
        )
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (SchemaCompatibilityError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                event_uid, model_name, model_version, feature_schema_version,
                horizon_days, predicted_risk, actual_final_risk, prediction_error,
                details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["event_uid"],
                result["model_name"],
                result["model_version"],
                result["feature_schema_version"],
                result["horizon_days"],
                result["predicted_risk"],
                result["actual_final_risk"],
                result["prediction_error"],
                json.dumps({"risk_category": result["risk_category"]}),
                result["timestamp"],
            ),
        )

    record_activity(
        settings.sqlite_db_path,
        action_type="PREDICTION_GENERATED",
        summary=(
            f"Predicted {result['predicted_risk']:.3f} ({result['risk_category']}) for "
            f"{req.event_uid} via {req.model_name} @ H={req.horizon_days}d."
        ),
        metadata={"event_uid": req.event_uid, "model_name": req.model_name},
    )
    return result


@router.get("/history")
def get_prediction_history(
    limit: int = 30,
    settings: Settings = Depends(get_settings),
) -> List[Dict[str, Any]]:
    bounded = max(1, min(limit, 100))
    with get_connection(settings.sqlite_db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?", (bounded,)
        ).fetchall()
    return [
        {
            "id": row["id"],
            "event_uid": row["event_uid"],
            "model_name": row["model_name"],
            "model_version": row["model_version"],
            "feature_schema_version": row["feature_schema_version"],
            "horizon_days": row["horizon_days"],
            "predicted_risk": row["predicted_risk"],
            "actual_final_risk": row["actual_final_risk"],
            "prediction_error": row["prediction_error"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]
