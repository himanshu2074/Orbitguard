"""Pydantic schemas for orbital simulation and avoidance manoeuvre optimization."""

from typing import Dict, Optional

from pydantic import BaseModel, Field


class SimulationRunRequest(BaseModel):
    scenario_id: str = "leo_sso_conjunction_v1"
    include_j2: Optional[bool] = None
    duration_seconds: Optional[float] = Field(default=None, ge=600.0, le=20000.0)
    dt_seconds: Optional[float] = Field(default=None, ge=5.0, le=120.0)


class ManoeuvreConstraintsInput(BaseModel):
    max_dv_mps: Optional[float] = Field(default=None, gt=0.0, le=50.0)
    min_safe_miss_distance_km: Optional[float] = Field(default=None, gt=0.1, le=100.0)
    max_orbit_deviation_km: Optional[float] = Field(default=None, gt=0.1, le=200.0)
    min_burn_time_s: Optional[float] = Field(default=None, ge=10.0, le=10000.0)
    max_burn_time_s: Optional[float] = Field(default=None, ge=20.0, le=15000.0)


class ObjectiveWeightsInput(BaseModel):
    risk_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    fuel_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    deviation_weight: float = Field(default=0.20, ge=0.0, le=1.0)


class ManoeuvreOptimizeRequest(BaseModel):
    scenario_id: str = "leo_sso_conjunction_v1"
    include_j2: Optional[bool] = None
    constraints: Optional[ManoeuvreConstraintsInput] = None
    weights: Optional[ObjectiveWeightsInput] = None
