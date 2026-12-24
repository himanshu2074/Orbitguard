"""Phase 1 API and core database verification tests."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.database import init_db
from backend.app.main import create_app


def test_health_endpoint_returns_operational_status(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_og.db"
    init_db(db_file)

    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("DATA_RAW_DIR", "data/raw")
    from backend.app.core import config as cfg

    cfg.get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend_online"] is True
        assert body["feature_schema_version"] == "esa_cdm_v1"
        assert body["dataset"]["train_csv_available"] is True
        assert body["dataset"]["test_csv_available"] is True
        assert isinstance(body["recent_activity"], list)

        post_resp = client.post(
            "/api/activity",
            json={"action_type": "TEST_EVENT", "summary": "Phase 1 smoke test", "metadata": {"ok": True}},
        )
        assert post_resp.status_code == 201
        assert post_resp.json()["action_type"] == "TEST_EVENT"
    cfg.get_settings.cache_clear()
