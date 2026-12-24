"""Server-paginated ESA conjunction event routes backed by SQLite index."""

import math
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import get_connection, record_activity
from backend.app.data.loader import build_event_index, load_single_event_rows
from backend.app.ml.inference import classify_risk_band
from backend.app.schemas.ml import EventDetailResponse, EventSummaryItem, PaginatedEventsResponse

router = APIRouter(prefix="/api/events", tags=["events"])


def _ensure_index(settings: Settings) -> None:
    build_event_index(
        settings.sqlite_db_path,
        settings.train_csv_path,
        settings.test_csv_path,
        force_rebuild=False,
    )


def _row_to_summary(row, settings: Settings) -> EventSummaryItem:
    final_risk = float(row["final_risk"])
    cat = classify_risk_band(
        final_risk,
        settings.risk_threshold_moderate,
        settings.risk_threshold_high,
        settings.risk_threshold_critical,
    )
    return EventSummaryItem(
        event_uid=row["event_uid"],
        partition=row["partition"],
        raw_event_id=int(row["raw_event_id"]),
        mission_id=int(row["mission_id"]) if row["mission_id"] is not None else None,
        c_object_type=str(row["c_object_type"]),
        num_observations=int(row["num_observations"]),
        first_time_to_tca=round(float(row["first_time_to_tca"]), 4),
        last_time_to_tca=round(float(row["last_time_to_tca"]), 4),
        min_miss_distance=round(float(row["min_miss_distance"]), 2),
        last_miss_distance=round(float(row["last_miss_distance"]), 2),
        last_relative_speed=round(float(row["last_relative_speed"]), 2),
        final_risk=round(final_risk, 4),
        max_observed_risk=round(float(row["max_observed_risk"]), 4),
        risk_category=cat,
        eligible_h2=bool(row["eligible_h2"]),
        eligible_h1=bool(row["eligible_h1"]),
        eligible_h05=bool(row["eligible_h05"]),
    )


@router.get("", response_model=PaginatedEventsResponse)
def list_events(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    search: Optional[str] = Query(default=None, max_length=64),
    partition: Optional[str] = Query(default=None, pattern="^(train|test)$"),
    object_type: Optional[str] = Query(default=None, max_length=32),
    risk_category: Optional[str] = Query(default=None, pattern="^(Low|Moderate|High|Critical)$"),
    eligible_h2_only: bool = False,
    sort_by: str = Query(default="final_risk", pattern="^(final_risk|min_miss_distance|last_time_to_tca|last_relative_speed|num_observations|raw_event_id)$"),
    sort_dir: str = Query(default="desc", pattern="^(asc|desc)$"),
    settings: Settings = Depends(get_settings),
) -> PaginatedEventsResponse:
    """Return paginated, filtered, sorted ESA conjunction events without loading CSVs into memory."""
    _ensure_index(settings)

    clauses = ["1=1"]
    params = []

    if partition:
        clauses.append("partition = ?")
        params.append(partition)
    if object_type:
        clauses.append("c_object_type = ?")
        params.append(object_type)
    if eligible_h2_only:
        clauses.append("eligible_h2 = 1")
    if search:
        s = search.strip()
        clauses.append("(event_uid LIKE ? OR CAST(raw_event_id AS TEXT) LIKE ? OR c_object_type LIKE ?)")
        params.extend([f"%{s}%", f"%{s}%", f"%{s}%"])

    if risk_category == "Low":
        clauses.append("final_risk < ?")
        params.append(settings.risk_threshold_moderate)
    elif risk_category == "Moderate":
        clauses.append("final_risk >= ? AND final_risk < ?")
        params.extend([settings.risk_threshold_moderate, settings.risk_threshold_high])
    elif risk_category == "High":
        clauses.append("final_risk >= ? AND final_risk < ?")
        params.extend([settings.risk_threshold_high, settings.risk_threshold_critical])
    elif risk_category == "Critical":
        clauses.append("final_risk >= ?")
        params.append(settings.risk_threshold_critical)

    where_sql = " AND ".join(clauses)
    order_dir = "ASC" if sort_dir == "asc" else "DESC"
    offset = (page - 1) * page_size

    with get_connection(settings.sqlite_db_path) as conn:
        total = int(conn.execute(f"SELECT COUNT(*) FROM esa_events WHERE {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"SELECT * FROM esa_events WHERE {where_sql} ORDER BY {sort_by} {order_dir} LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()

    total_pages = max(1, math.ceil(total / page_size))
    return PaginatedEventsResponse(
        items=[_row_to_summary(r, settings) for r in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        thresholds={
            "moderate": settings.risk_threshold_moderate,
            "high": settings.risk_threshold_high,
            "critical": settings.risk_threshold_critical,
        },
    )


@router.get("/{event_uid}", response_model=EventDetailResponse)
def get_event_detail(
    event_uid: str,
    settings: Settings = Depends(get_settings),
) -> EventDetailResponse:
    """Return summary and chronological CDM observations for a partition-prefixed event_uid."""
    _ensure_index(settings)
    with get_connection(settings.sqlite_db_path) as conn:
        row = conn.execute("SELECT * FROM esa_events WHERE event_uid = ?", (event_uid,)).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Event '{event_uid}' not found. Use partition-prefixed IDs such as 'train_0' or 'test_0'.",
        )

    df = load_single_event_rows(event_uid, settings.train_csv_path, settings.test_csv_path)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail=f"CSV records missing for '{event_uid}'.")

    # Select clean telemetry columns for inspection while keeping JSON finite
    telemetry_cols = [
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
        "mahalanobis_distance",
        "c_object_type",
        "t_sigma_r",
        "c_sigma_r",
        "t_sigma_t",
        "c_sigma_t",
        "t_sigma_n",
        "c_sigma_n",
        "t_h_apo",
        "t_h_per",
        "c_h_apo",
        "c_h_per",
        "geocentric_latitude",
        "azimuth",
        "elevation",
        "F10",
        "AP",
    ]
    present = [c for c in telemetry_cols if c in df.columns]
    clean_df = df[present].where(df[present].notna(), None)
    observations = clean_df.to_dict(orient="records")

    record_activity(
        settings.sqlite_db_path,
        action_type="EVENT_SELECTED",
        summary=f"Inspected ESA conjunction event {event_uid} ({len(observations)} CDMs).",
        metadata={"event_uid": event_uid},
    )

    return EventDetailResponse(
        summary=_row_to_summary(row, settings),
        observations=observations,
        disclaimers=[
            "ESA CDM 'risk' is an ESA-derived log10 collision probability estimate floored at -30.0, not an observed collision.",
            "Relative RTN coordinates represent encounter geometry at TCA; full absolute ECI spacecraft identities are anonymized in the ESA CSV.",
        ],
    )
