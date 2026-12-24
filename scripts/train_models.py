"""CLI entrypoint to build the SQLite event index and train all OrbitalGuard AI models."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.core.database import init_db
from backend.app.core.logging import setup_logging
from backend.app.ml.training_pipeline import run_full_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OrbitalGuard AI models on canonical data/raw CSVs.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["xgboost", "lstm", "transformer"],
        choices=["xgboost", "lstm", "transformer"],
    )
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.logs_path)
    init_db(settings.sqlite_db_path)

    summary = run_full_training_pipeline(
        settings=settings,
        models_to_train=tuple(args.models),
        seed=args.seed,
        epochs=args.epochs,
    )
    print(json.dumps({k: v["horizon_metrics"]["2.0"]["metrics"] for k, v in summary["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
