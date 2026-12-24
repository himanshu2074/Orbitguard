"""End-to-end API integration tests across simulation, optimization, events, and trained models."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.core import config as cfg
from backend.app.core.database import init_db
from backend.app.main import create_app


def test_simulation_and_manoeuvre_endpoints(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_og_full.db"
    init_db(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("DATA_RAW_DIR", "data/raw")
    cfg.get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # 1. Scenarios list
        sc_resp = client.get("/api/simulation/scenarios")
        assert sc_resp.status_code == 200
        scenarios = sc_resp.json()
        assert len(scenarios) == 4
        assert scenarios[0]["data_source"] == "SIMULATED_PHYSICS"

        # 2. Run simulation
        run_resp = client.post(
            "/api/simulation/run",
            json={"scenario_id": "leo_sso_conjunction_v1", "include_j2": True},
        )
        assert run_resp.status_code == 200
        sim_body = run_resp.json()
        assert sim_body["closest_approach"]["miss_distance_km"] < 1.0
        assert len(sim_body["spacecraft"]["positions_km"]) == len(sim_body["time_seconds"])

        # 3. Feasible manoeuvre optimization
        opt_resp = client.post(
            "/api/manoeuvres/optimize",
            json={"scenario_id": "leo_sso_conjunction_v1"},
        )
        assert opt_resp.status_code == 200
        opt_body = opt_resp.json()
        assert opt_body["feasibility_status"] in ("OPTIMAL", "FEASIBLE")
        assert opt_body["constraints_satisfied"] is True
        assert (
            opt_body["comparison"]["optimized_miss_distance_km"]
            > opt_body["comparison"]["baseline_miss_distance_km"]
        )

        # 4. Intentionally infeasible manoeuvre optimization
        inf_resp = client.post(
            "/api/manoeuvres/optimize",
            json={
                "scenario_id": "tight_budget_stress_test_v1",
                "constraints": {
                    "max_dv_mps": 0.1,
                    "min_safe_miss_distance_km": 20.0,
                    "max_orbit_deviation_km": 1.0,
                },
            },
        )
        assert inf_resp.status_code == 200
        inf_body = inf_resp.json()
        assert inf_body["feasibility_status"] == "INFEASIBLE"
        assert inf_body["constraints_satisfied"] is False
        assert inf_body["infeasibility_reason"] is not None

        # 5. History persisted in SQLite
        hist_resp = client.get("/api/manoeuvres/leo_sso_conjunction_v1")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) >= 1

        # 6. Trained models inference & real performance summary
        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        avail = {m["model_name"]: m["available"] for m in models_resp.json()["models"]}
        assert all(avail.values())

        for model_name in ("xgboost", "lstm", "transformer"):
            pred = client.post(
                "/api/predictions",
                json={"event_uid": "train_2", "model_name": model_name, "horizon_days": 2.0},
            )
            assert pred.status_code == 200
            p_body = pred.json()
            assert -30.0 <= p_body["predicted_risk"] <= 0.0
            assert p_body["feature_schema_version"] == "esa_cdm_v1"
            assert len(p_body["feature_explanations"]) > 0

        perf_resp = client.get("/api/performance/summary")
        assert perf_resp.status_code == 200
        perf_body = perf_resp.json()
        assert perf_body["available"] is True
        assert set(perf_body["models"].keys()) == {"xgboost", "lstm", "transformer"}

    cfg.get_settings.cache_clear()
