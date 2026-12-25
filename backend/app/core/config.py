
"""Application configuration using project-relative paths and environment overrides."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized configuration for OrbitGuard AI backend."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "OrbitGuard AI"
    app_version: str = "0.1.0"
    orbitguard_env: str = "development"
    orbitguard_api_host: str = "127.0.0.1"
    orbitguard_api_port: int = 8000

    orbitguard_cors_origins: str = (
        "http://localhost:5173,"
        "http://127.0.0.1:5173,"
        "https://orbitguard-bjr.pages.dev"
    )

    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"
    db_path: str = "backend/data_store/orbitalguard.db"
    models_dir: str = "backend/models"
    results_dir: str = "backend/results"
    logs_dir: str = "backend/logs"

    feature_schema_version: str = "esa_cdm_v1"
    risk_threshold_moderate: float = -6.0
    risk_threshold_high: float = -5.0
    risk_threshold_critical: float = -4.0

    def resolve_path(self, relative_or_abs: str) -> Path:
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def raw_data_path(self) -> Path:
        return self.resolve_path(self.data_raw_dir)

    @property
    def train_csv_path(self) -> Path:
        return self.raw_data_path / "train_data.csv"

    @property
    def test_csv_path(self) -> Path:
        return self.raw_data_path / "test_data.csv"

    @property
    def processed_data_path(self) -> Path:
        return self.resolve_path(self.data_processed_dir)

    @property
    def sqlite_db_path(self) -> Path:
        return self.resolve_path(self.db_path)

    @property
    def models_path(self) -> Path:
        return self.resolve_path(self.models_dir)

    @property
    def results_path(self) -> Path:
        return self.resolve_path(self.results_dir)

    @property
    def logs_path(self) -> Path:
        return self.resolve_path(self.logs_dir)

    @property
    def cors_origins_list(self) -> List[str]:
        return [
            origin.strip()
            for origin in self.orbitguard_cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
