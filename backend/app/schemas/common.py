"""Shared Pydantic schemas for system health, mission overview, and error payloads."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DatasetStatus(BaseModel):
    canonical_dir: str
    train_csv_available: bool
    test_csv_available: bool
    train_size_bytes: int = 0
    test_size_bytes: int = 0
    index_built: bool = False
    total_train_events: Optional[int] = None
    total_test_events: Optional[int] = None
    high_risk_train_events: Optional[int] = None


class ModelAvailability(BaseModel):
    xgboost_available: bool = False
    lstm_available: bool = False
    transformer_available: bool = False
    active_models: List[Dict[str, Any]] = Field(default_factory=list)


class ActivityItem(BaseModel):
    id: int
    action_type: str
    summary: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ActivityCreateRequest(BaseModel):
    action_type: str = Field(..., min_length=2, max_length=64)
    summary: str = Field(..., min_length=2, max_length=300)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    feature_schema_version: str
    backend_online: bool
    sqlite_ready: bool
    simulation_engine_ready: bool
    dataset: DatasetStatus
    models: ModelAvailability
    metrics: Dict[str, Any]
    recent_activity: List[ActivityItem]
    disclaimers: List[str]
