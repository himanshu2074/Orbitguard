
"""Dataset loading, partition-prefixed UID assignment, and SQLite event indexing."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.database import get_connection
from backend.app.data.schema import TARGET_COLUMN

logger = logging.getLogger("orbitalguard.data.loader")

EVENT_INDEX_SQL = """
CREATE TABLE IF NOT EXISTS esa_events (
    event_uid TEXT PRIMARY KEY,
    partition TEXT NOT NULL,
    raw_event_id INTEGER NOT NULL,
    mission_id INTEGER,
    c_object_type TEXT,
    num_observations INTEGER NOT NULL,
    first_time_to_tca REAL NOT NULL,
    last_time_to_tca REAL NOT NULL,
    min_miss_distance REAL NOT NULL,
    last_miss_distance REAL NOT NULL,
    last_relative_speed REAL NOT NULL,
    final_risk REAL NOT NULL,
    max_observed_risk REAL NOT NULL,
    eligible_h2 INTEGER NOT NULL,
    eligible_h1 INTEGER NOT NULL,
    eligible_h05 INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_esa_events_partition ON esa_events(partition);
CREATE INDEX IF NOT EXISTS idx_esa_events_final_risk ON esa_events(final_risk);
CREATE INDEX IF NOT EXISTS idx_esa_events_miss ON esa_events(min_miss_distance);
"""


def make_event_uid(partition: str, raw_event_id: int) -> str:
    """Create globally unique partition-prefixed event identifier."""
    return f"{partition}_{int(raw_event_id)}"


def load_partition_dataframe(csv_path: Path, partition: str) -> pd.DataFrame:
    """Load an ESA CSV partition, assign event_uid, and sort chronologically toward TCA."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Canonical ESA dataset not found at {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    df["partition"] = partition
    df["raw_event_id"] = df["event_id"].astype(int)
    df["event_uid"] = [
        f"{partition}_{eid}" for eid in df["raw_event_id"].to_numpy()
    ]
    df["_row_order"] = np.arange(len(df), dtype=np.int64)

    # Sort each event chronologically toward TCA.
    df = df.sort_values(
        by=["raw_event_id", "time_to_tca", "_row_order"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    df = df.drop(columns=["_row_order"])
    return df


def summarize_events(df: pd.DataFrame) -> pd.DataFrame:
    """Compute one summary record per unique event_uid for fast SQLite pagination."""
    grouped = df.groupby("event_uid", sort=False)
    records: List[Dict] = []

    for event_uid, grp in grouped:
        tca = grp["time_to_tca"].to_numpy(dtype=float)
        risks = grp[TARGET_COLUMN].to_numpy(dtype=float)
        miss = grp["miss_distance"].to_numpy(dtype=float)
        speed = grp["relative_speed"].to_numpy(dtype=float)

        final_risk = float(risks[-1])
        valid_final = int(np.isfinite(final_risk))

        records.append(
            {
                "event_uid": event_uid,
                "partition": str(grp["partition"].iloc[0]),
                "raw_event_id": int(grp["raw_event_id"].iloc[0]),
                "mission_id": (
                    int(grp["mission_id"].iloc[0])
                    if pd.notna(grp["mission_id"].iloc[0])
                    else None
                ),
                "c_object_type": str(grp["c_object_type"].iloc[-1]),
                "num_observations": int(len(grp)),
                "first_time_to_tca": float(tca[0]),
                "last_time_to_tca": float(tca[-1]),
                "min_miss_distance": float(np.nanmin(miss)),
                "last_miss_distance": float(miss[-1]),
                "last_relative_speed": float(speed[-1]),
                "final_risk": final_risk,
                "max_observed_risk": float(np.nanmax(risks)),
                "eligible_h2": int(
                    valid_final and np.any(tca >= 2.0) and np.any(tca < 2.0)
                ),
                "eligible_h1": int(
                    valid_final and np.any(tca >= 1.0) and np.any(tca < 1.0)
                ),
                "eligible_h05": int(
                    valid_final and np.any(tca >= 0.5) and np.any(tca < 0.5)
                ),
            }
        )

    return pd.DataFrame.from_records(records)


def stream_partition_summaries(
    csv_path: Path,
    partition: str,
    chunksize: int = 5000,
) -> List[tuple]:
    """
    Summarize a CSV partition incrementally.

    Reads a limited number of CSV rows at a time instead of loading the
    entire dataset into memory. Maintains only one compact summary per event.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Canonical ESA dataset not found at {csv_path}")

    events: Dict[int, Dict] = {}
    row_offset = 0

    logger.info(
        "Streaming %s dataset from %s with chunksize=%d",
        partition,
        csv_path,
        chunksize,
    )

    required_columns = [
        "event_id",
        "time_to_tca",
        "miss_distance",
        "relative_speed",
        "mission_id",
        "c_object_type",
        TARGET_COLUMN,
    ]

    for chunk in pd.read_csv(
        csv_path,
        usecols=required_columns,
        chunksize=chunksize,
    ):
        chunk["event_id"] = chunk["event_id"].astype(int)

        for raw_event_id, grp in chunk.groupby("event_id", sort=False):
            raw_event_id = int(raw_event_id)

            # Preserve the original stable descending TCA ordering.
            ordered = grp.sort_values(
                by="time_to_tca",
                ascending=False,
                kind="mergesort",
            )

            first_row = ordered.iloc[0]
            last_row = ordered.iloc[-1]

            first_position = row_offset + int(
                grp.index.get_loc(first_row.name)
            )
            last_position = row_offset + int(
                grp.index.get_loc(last_row.name)
            )

            first_tca = float(first_row["time_to_tca"])
            last_tca = float(last_row["time_to_tca"])

            miss_min = float(
                pd.to_numeric(
                    grp["miss_distance"], errors="coerce"
                ).min()
            )

            risk_max = float(
                pd.to_numeric(
                    grp[TARGET_COLUMN], errors="coerce"
                ).max()
            )

            if raw_event_id not in events:
                mission_value = first_row["mission_id"]

                events[raw_event_id] = {
                    "count": 0,
                    "first_tca": first_tca,
                    "first_position": first_position,
                    "last_tca": last_tca,
                    "last_position": last_position,
                    "min_miss": miss_min,
                    "last_miss": float(last_row["miss_distance"]),
                    "last_speed": float(last_row["relative_speed"]),
                    "final_risk": float(last_row[TARGET_COLUMN]),
                    "max_risk": risk_max,
                    "mission_id": (
                        int(mission_value)
                        if pd.notna(mission_value)
                        else None
                    ),
                    "object_type": str(last_row["c_object_type"]),
                }

            state = events[raw_event_id]
            state["count"] += len(grp)

            # Preserve the first row after the global stable sort:
            # highest TCA, with earliest original row winning ties.
            if (
                first_tca > state["first_tca"]
                or (
                    first_tca == state["first_tca"]
                    and first_position < state["first_position"]
                )
            ):
                state["first_tca"] = first_tca
                state["first_position"] = first_position

                mission_value = first_row["mission_id"]
                state["mission_id"] = (
                    int(mission_value)
                    if pd.notna(mission_value)
                    else None
                )

            # Preserve the final row after the global stable sort:
            # lowest TCA, with latest original row winning ties.
            if (
                last_tca < state["last_tca"]
                or (
                    last_tca == state["last_tca"]
                    and last_position > state["last_position"]
                )
            ):
                state["last_tca"] = last_tca
                state["last_position"] = last_position
                state["last_miss"] = float(last_row["miss_distance"])
                state["last_speed"] = float(last_row["relative_speed"])
                state["final_risk"] = float(last_row[TARGET_COLUMN])
                state["object_type"] = str(last_row["c_object_type"])

            # Aggregate values across every observation of the event.
            if not np.isnan(miss_min):
                current_min = state["min_miss"]
                state["min_miss"] = (
                    miss_min
                    if np.isnan(current_min)
                    else min(current_min, miss_min)
                )

            if not np.isnan(risk_max):
                current_max = state["max_risk"]
                state["max_risk"] = (
                    risk_max
                    if np.isnan(current_max)
                    else max(current_max, risk_max)
                )

        row_offset += len(chunk)

        logger.info(
            "%s dataset progress: %d rows processed, %d unique events",
            partition,
            row_offset,
            len(events),
        )

    rows = []

    for raw_event_id, state in events.items():
        final_risk = state["final_risk"]
        valid_final = int(np.isfinite(final_risk))

        first_tca = state["first_tca"]
        last_tca = state["last_tca"]

        rows.append(
            (
                make_event_uid(partition, raw_event_id),
                partition,
                raw_event_id,
                state["mission_id"],
                state["object_type"],
                state["count"],
                first_tca,
                last_tca,
                float(state["min_miss"]),
                state["last_miss"],
                state["last_speed"],
                final_risk,
                float(state["max_risk"]),
                int(valid_final and first_tca >= 2.0 and last_tca < 2.0),
                int(valid_final and first_tca >= 1.0 and last_tca < 1.0),
                int(valid_final and first_tca >= 0.5 and last_tca < 0.5),
            )
        )

    logger.info(
        "Finished %s dataset: %d rows, %d unique events",
        partition,
        row_offset,
        len(rows),
    )

    return rows


def build_event_index(
    db_path: Path,
    train_csv_path: Path,
    test_csv_path: Path,
    force_rebuild: bool = False,
) -> Tuple[int, int]:
    """Populate SQLite esa_events index using memory-efficient CSV streaming."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    insert_sql = """
        INSERT INTO esa_events (
            event_uid, partition, raw_event_id, mission_id, c_object_type,
            num_observations, first_time_to_tca, last_time_to_tca,
            min_miss_distance, last_miss_distance, last_relative_speed,
            final_risk, max_observed_risk, eligible_h2, eligible_h1, eligible_h05
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    with get_connection(db_path) as conn:
        conn.executescript(EVENT_INDEX_SQL)

        existing_count = conn.execute(
            "SELECT COUNT(*) FROM esa_events"
        ).fetchone()[0]

        if existing_count > 0 and not force_rebuild:
            train_cnt = conn.execute(
                "SELECT COUNT(*) FROM esa_events WHERE partition='train'"
            ).fetchone()[0]

            test_cnt = conn.execute(
                "SELECT COUNT(*) FROM esa_events WHERE partition='test'"
            ).fetchone()[0]

            return int(train_cnt), int(test_cnt)

        logger.info(
            "Building SQLite esa_events index from %s and %s",
            train_csv_path,
            test_csv_path,
        )

        # Clear the old index before rebuilding.
        conn.execute("DELETE FROM esa_events")

        # Process and insert the training partition first.
        train_rows = stream_partition_summaries(
            train_csv_path,
            "train",
        )

        conn.executemany(insert_sql, train_rows)
        train_count = len(train_rows)

        del train_rows

        # Process the test partition separately.
        test_rows = stream_partition_summaries(
            test_csv_path,
            "test",
        )

        conn.executemany(insert_sql, test_rows)
        test_count = len(test_rows)

        del test_rows

    logger.info(
        "SQLite event index completed: %d train events, %d test events",
        train_count,
        test_count,
    )

    return train_count, test_count


def load_single_event_rows(
    event_uid: str,
    train_csv_path: Path,
    test_csv_path: Path,
    chunksize: int = 25000,
) -> Optional[pd.DataFrame]:
    """Stream-filter a single partition-prefixed event from canonical CSVs."""
    if "_" not in event_uid:
        return None

    partition, raw_id_str = event_uid.split("_", 1)

    if partition not in ("train", "test") or not raw_id_str.isdigit():
        return None

    raw_id = int(raw_id_str)
    csv_path = train_csv_path if partition == "train" else test_csv_path

    if not csv_path.is_file():
        return None

    matched_chunks = []

    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunksize,
        low_memory=False,
    ):
        sub = chunk[chunk["event_id"] == raw_id]

        if not sub.empty:
            matched_chunks.append(sub)

    if not matched_chunks:
        return None

    df = pd.concat(matched_chunks, ignore_index=True)
    df["partition"] = partition
    df["raw_event_id"] = df["event_id"].astype(int)
    df["event_uid"] = event_uid

    df = df.sort_values(
        by="time_to_tca",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    return df
