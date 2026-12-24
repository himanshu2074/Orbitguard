"""Pydantic schemas for ESA conjunction events, versioned models, predictions, and training jobs."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class EventSummaryItem(BaseModel):
    event_uid: str
    partition: str
    raw_event_id: int
    mission_id: Optional[int] = None
    c_object_type: str
    num_observations: int
    first_time_to_tca: float
    last_time_to_tca: float
    min_miss_distance: float
    last_miss_distance: float
    last_relative_speed: float
    final_risk: float
    max_observed_risk: float
    risk_category: str
    eligible_h2: bool
    eligible_h1: bool
    eligible_h05: bool
    data_source: str = "ESA_HISTORICAL_CDM"


class PaginatedEventsResponse(BaseModel):
    items: List[EventSummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    thresholds: Dict[str, float]


class EventDetailResponse(BaseModel):
    summary: EventSummaryItem
    observations: List[Dict[str, Any]]
    disclaimers: List[str]


class PredictionRequest(BaseModel):
    event_uid: str = Field(..., min_length=3, max_length=64)
    model_name: Literal["xgboost", "lstm", "transformer"] = "xgboost"
    model_version: Optional[str] = None
    horizon_days: float = Field(default=2.0, ge=0.1, le=7.0)


class TrainModelsRequest(BaseModel):
    models: List[Literal["xgboost", "lstm", "transformer"]] = Field(
        default_factory=lambda: ["xgboost", "lstm", "transformer"]
    )
    epochs: int = Field(default=20, ge=2, le=100)
    seed: int = 42
