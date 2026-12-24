"""SQLite database initialization and activity/state persistence."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS activity_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uid TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    horizon_days REAL NOT NULL,
    predicted_risk REAL NOT NULL,
    actual_final_risk REAL,
    prediction_error REAL,
    details_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manoeuvre_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    feasibility_status TEXT NOT NULL,
    baseline_miss_km REAL NOT NULL,
    optimized_miss_km REAL,
    delta_v_mps REAL,
    orbit_deviation_km REAL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    models_requested TEXT NOT NULL,
    progress_message TEXT,
    error_message TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
"""


def init_db(db_path: Path) -> None:
    """Ensure SQLite directory and core tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def record_activity(
    db_path: Path,
    action_type: str,
    summary: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist an operational mission-control activity entry."""
    now = datetime.now(timezone.utc).isoformat()
    meta_str = json.dumps(metadata or {})
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO activity_log (action_type, summary, metadata_json, created_at) VALUES (?, ?, ?, ?)",
            (action_type, summary, meta_str, now),
        )
        entry_id = cur.lastrowid
    return {
        "id": entry_id,
        "action_type": action_type,
        "summary": summary,
        "metadata": metadata or {},
        "created_at": now,
    }


def list_activities(db_path: Path, limit: int = 15) -> List[Dict[str, Any]]:
    """Fetch recent activity entries ordered newest-first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, action_type, summary, metadata_json, created_at "
            "FROM activity_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "action_type": row["action_type"],
            "summary": row["summary"],
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_overview_counts(db_path: Path) -> Dict[str, int]:
    """Return persisted prediction and avoidance run counts from SQLite."""
    with get_connection(db_path) as conn:
        pred_count = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        man_count = conn.execute("SELECT COUNT(*) FROM manoeuvre_runs").fetchone()[0]
        act_count = conn.execute("SELECT COUNT(*) FROM activity_log").fetchone()[0]
    return {
        "predictions_recorded": int(pred_count),
        "avoidance_runs_completed": int(man_count),
        "activities_logged": int(act_count),
    }
