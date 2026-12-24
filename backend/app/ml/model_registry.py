"""Versioned model registry with strict feature-schema compatibility validation and caching."""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from backend.app.data.preprocessing import ESAPreprocessor
from backend.app.data.schema import FEATURE_SCHEMA_VERSION

SUPPORTED_MODEL_FAMILIES = ("xgboost", "lstm", "transformer")


class ModelNotTrainedError(FileNotFoundError):
    """Raised when an operator requests inference for an untrained model family."""


class SchemaCompatibilityError(ValueError):
    """Raised when a model bundle's feature_schema_version or fingerprint mismatches."""


def make_model_version(prefix: str = "v1.0.0") -> str:
    """Create a deterministic timestamped version identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}"


class ModelRegistry:
    """Thread-safe disk registry and lazy cache for versioned ML bundles."""

    def __init__(self, models_dir: Path, expected_schema_version: str = FEATURE_SCHEMA_VERSION) -> None:
        self.models_dir = models_dir
        self.expected_schema_version = expected_schema_version
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def get_active_metadata(self, model_name: str) -> Optional[Dict[str, Any]]:
        if model_name not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"Unsupported model family '{model_name}'")
        active_path = self.models_dir / model_name / "active.json"
        if not active_path.is_file():
            return None
        return json.loads(active_path.read_text(encoding="utf-8"))

    def list_models(self) -> List[Dict[str, Any]]:
        """List all supported model families, their trained versions, and active status."""
        results: List[Dict[str, Any]] = []
        for family in SUPPORTED_MODEL_FAMILIES:
            family_dir = self.models_dir / family
            active_meta = self.get_active_metadata(family)
            versions: List[str] = []
            if family_dir.is_dir():
                versions = sorted(
                    [p.name for p in family_dir.iterdir() if p.is_dir() and (p / "metadata.json").is_file()],
                    reverse=True,
                )
            results.append(
                {
                    "model_name": family,
                    "available": active_meta is not None,
                    "active_version": active_meta.get("model_version") if active_meta else None,
                    "feature_schema_version": (
                        active_meta.get("feature_schema_version")
                        if active_meta
                        else self.expected_schema_version
                    ),
                    "versions": versions,
                    "metadata": active_meta,
                }
            )
        return results

    def save_bundle(
        self,
        model_name: str,
        model_version: str,
        preprocessor: ESAPreprocessor,
        metadata: Dict[str, Any],
        save_weights_fn,
    ) -> Path:
        """Persist weights, preprocessor, and metadata under models/<family>/<version>/."""
        bundle_dir = self.models_dir / model_name / model_version
        bundle_dir.mkdir(parents=True, exist_ok=True)

        save_weights_fn(bundle_dir)
        joblib.dump(preprocessor, bundle_dir / "preprocessor.joblib")

        full_meta = {
            **metadata,
            "model_name": model_name,
            "model_version": model_version,
            "feature_schema_version": preprocessor.feature_schema_version,
            "schema_fingerprint": preprocessor.schema_fingerprint,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (bundle_dir / "metadata.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
        (self.models_dir / model_name / "active.json").write_text(
            json.dumps(full_meta, indent=2), encoding="utf-8"
        )
        self.clear_cache()
        return bundle_dir

    def load_bundle(self, model_name: str, model_version: Optional[str] = None) -> Dict[str, Any]:
        """Load and cache a trained model bundle after enforcing schema compatibility."""
        if model_name not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(f"Unsupported model family '{model_name}'")

        if model_version is None:
            active = self.get_active_metadata(model_name)
            if active is None:
                raise ModelNotTrainedError(
                    f"Model '{model_name}' has not been trained yet. Run model training before inference."
                )
            model_version = str(active["model_version"])

        cache_key = (model_name, model_version)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

        bundle_dir = self.models_dir / model_name / model_version
        meta_path = bundle_dir / "metadata.json"
        prep_path = bundle_dir / "preprocessor.joblib"
        if not meta_path.is_file() or not prep_path.is_file():
            raise ModelNotTrainedError(
                f"Incomplete or missing bundle for '{model_name}' version '{model_version}'."
            )

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        preprocessor: ESAPreprocessor = joblib.load(prep_path)

        if metadata.get("feature_schema_version") != self.expected_schema_version:
            raise SchemaCompatibilityError(
                f"Model schema '{metadata.get('feature_schema_version')}' mismatches expected "
                f"'{self.expected_schema_version}'."
            )
        if metadata.get("schema_fingerprint") != preprocessor.schema_fingerprint:
            raise SchemaCompatibilityError("Model metadata schema_fingerprint mismatches preprocessor.")

        bundle: Dict[str, Any] = {
            "model_name": model_name,
            "model_version": model_version,
            "bundle_dir": bundle_dir,
            "metadata": metadata,
            "preprocessor": preprocessor,
        }

        if model_name == "xgboost":
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(bundle_dir / "model.json"))
            bundle["model"] = booster
        elif model_name == "lstm":
            import torch
            from backend.app.ml.train_lstm import ConjunctionLSTM

            ckpt = torch.load(bundle_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
            cfg = ckpt["model_config"]
            model = ConjunctionLSTM(**cfg)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            bundle["model"] = model
        elif model_name == "transformer":
            import torch
            from backend.app.ml.train_transformer import ConjunctionTransformer

            ckpt = torch.load(bundle_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
            cfg = ckpt["model_config"]
            model = ConjunctionTransformer(**cfg)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            bundle["model"] = model

        with self._lock:
            self._cache[cache_key] = bundle
        return bundle
