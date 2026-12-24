"""Phase 2 API tests for event pagination, model status, and untrained-model error reporting."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.core import config as cfg
from backend.app.core.database import init_db
from backend.app.main import create_app


def test_events_pagination_and_untrained_prediction_guard(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_og_p2.db"
    models_dir = tmp_path / "models_empty"
    results_dir = tmp_path / "results_empty"
    init_db(db_file)

    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("RESULTS_DIR", str(results_dir))
    monkeypatch.setenv("DATA_RAW_DIR", "data/raw")
    cfg.get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # 1. Paginated events from canonical data/raw
        resp = client.get("/api/events?page=1&page_size=10&partition=test")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 2167
        assert len(body["items"]) == 10
        assert all(item["event_uid"].startswith("test_") for item in body["items"])

        # 2. Single event detail
        ev_uid = body["items"][0]["event_uid"]
        det = client.get(f"/api/events/{ev_uid}")
        assert det.status_code == 200
        assert det.json()["summary"]["event_uid"] == ev_uid
        assert len(det.json()["observations"]) >= 1

        # 3. Untrained model returns explicit 409 error instead of fake prediction
        pred_resp = client.post(
            "/api/predictions",
            json={"event_uid": ev_uid, "model_name": "xgboost", "horizon_days": 2.0},
        )
        assert pred_resp.status_code == 409
        assert "trained" in pred_resp.json()["detail"].lower()

        # 4. Performance empty state
        perf = client.get("/api/performance/summary")
        assert perf.status_code == 200
        assert perf.json()["available"] is False

    cfg.get_settings.cache_clear()
