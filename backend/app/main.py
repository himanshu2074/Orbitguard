"""OrbitalGuard AI FastAPI Application Entry Point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.events import router as events_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.manoeuvres import router as manoeuvres_router
from backend.app.api.routes.models import router as models_router
from backend.app.api.routes.predictions import router as predictions_router
from backend.app.api.routes.simulation import router as simulation_router
from backend.app.core.config import get_settings
from backend.app.core.database import init_db, list_activities, record_activity
from backend.app.core.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger = setup_logging(settings.logs_path)
    settings.models_path.mkdir(parents=True, exist_ok=True)
    settings.results_path.mkdir(parents=True, exist_ok=True)
    settings.processed_data_path.mkdir(parents=True, exist_ok=True)
    init_db(settings.sqlite_db_path)

    if not list_activities(settings.sqlite_db_path, limit=1):
        record_activity(
            settings.sqlite_db_path,
            action_type="SYSTEM_BOOT",
            summary="OrbitalGuard AI Mission Control backend initialized.",
            metadata={"feature_schema_version": settings.feature_schema_version},
        )
    logger.info("OrbitalGuard AI backend started (env=%s)", settings.orbitguard_env)
    yield
    logger.info("OrbitalGuard AI backend shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="AI-Powered Space Debris Collision Prediction and Autonomous Avoidance Simulation",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_origin_regex=r"https://([a-z0-9-]+\.)?orbitguard-bjr\.pages\.dev",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception):
        logger = setup_logging(settings.logs_path)
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check server logs for diagnostics."},
        )

    app.include_router(health_router)
    app.include_router(events_router)
    app.include_router(models_router)
    app.include_router(predictions_router)
    app.include_router(simulation_router)
    app.include_router(manoeuvres_router)
    return app


app = create_app()
