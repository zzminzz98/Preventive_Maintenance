import json
from pathlib import Path
from typing import Any

import joblib
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd

from src.risk_tier import classify_rul, load_thresholds
from src.validation import build_feature_schema, register_validation_handler

from src.security import get_configured_api_key, get_max_batch_size, is_api_key_valid

MODEL_PATH = Path("random_forest_baseline.pkl")
METADATA_PATH = Path("models/model_metadata.json")


def get_top_feature_for_row(model: Any, feature_names: list[str], row_df: pd.DataFrame) -> dict[str, Any]:
    """Return the feature with the largest global importance / local deviation."""
    importances = getattr(model, "feature_importances_", None)
    if importances is not None and len(importances) == len(feature_names):
        idx = int(np.argmax(importances))
        return {
            "feature": feature_names[idx],
            "importance": round(float(importances[idx]), 4),
        }
    return {"feature": feature_names[0] if feature_names else "unknown", "importance": None}


def load_artifacts(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> tuple[Any, dict[str, Any]]:
    """Load trained model and metadata JSON if present."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or [],
            }
        },
    )


def compute_uncertainty_band(predicted_rul: float, rmse: float) -> dict[str, float]:
    """Compute an approximate +/- RMSE uncertainty band around predicted RUL."""
    low = round(predicted_rul - rmse, 2)
    high = round(predicted_rul + rmse, 2)
    return {
        "plus_minus_cycles": round(rmse, 2),
        "lower_bound": low,
        "upper_bound": high,
    }


def collect_range_warnings(
    payload_dict: dict[str, float],
    training_bounds: dict[str, tuple[float, float]] | None,
) -> list[str]:
    """Return non-blocking warnings for features outside observed training bounds."""
    if not training_bounds:
        return []
    warnings: list[str] = []
    for feat, val in payload_dict.items():
        if feat in training_bounds:
            low, high = training_bounds[feat]
            if val < low or val > high:
                warnings.append(
                    f"{feat} ({val}) is outside training range [{low}, {high}]; prediction may extrapolate."
                )
    return warnings


def create_app(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app = FastAPI(
        title="Turbofan RUL Decision-Support API",
        version="1.0.0",
        description="Advisory RUL predictions for NASA C-MAPSS FD001. Outputs are advisory only.",
    )
    register_validation_handler(app)

    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Return a safe JSON 500 response for unhandled exceptions."""
        return _error_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An unexpected error occurred while processing the request.",
            details=[{"field": "prediction", "issue": "Inference failed safely without crashing."}],
        )

    app.add_exception_handler(Exception, unhandled_exception_handler)

    class ApiError(Exception):
        """Raised by routes and dependencies to return a standard JSON error."""

        def __init__(self, status_code: int, code: str, message: str):
            """Store the HTTP status, error code and message."""
            self.status_code, self.code, self.message = status_code, code, message

    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        """Return the standard JSON error body for an ApiError."""
        return _error_response(exc.status_code, exc.code, exc.message)
    
    app.add_exception_handler(ApiError, api_error_handler)
    
    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        """Enforce the optional API key; the key is read on every request."""
        if not is_api_key_valid(x_api_key, get_configured_api_key()):
            raise ApiError(401, "UNAUTHORIZED", "Missing or invalid API key.")

    try:
        model, metadata = load_artifacts(model_path, metadata_path)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1  # avoid parallel start-up cost on small requests
        feature_names: list[str] = list(metadata["features"])
        model_version: str = str(metadata.get("model_version", "unknown"))
        clip_upper = metadata.get("training_target_clip_upper", 125)
        metrics = metadata.get("metrics", {})
        rmse = float(
            metrics.get(
                "cv_5fold_crit_rmse",
                metrics.get("cv_5fold_overall_rmse", 18.0),
            )
        )
        raw_bounds = metadata.get("training_bounds")
        training_bounds: dict[str, tuple[float, float]] | None = (
            {k: (float(v[0]), float(v[1])) for k, v in raw_bounds.items()}
            if isinstance(raw_bounds, dict)
            else None
        )
        FeaturePayload = build_feature_schema(feature_names)
        green_min, yellow_min = load_thresholds()
        load_error: str | None = None
    except Exception as exc:
        model = None
        metadata = {}
        feature_names = []
        model_version = "unavailable"
        clip_upper = 125
        rmse = 18.0
        training_bounds = None
        FeaturePayload = None
        green_min, yellow_min = 100.0, 50.0
        load_error = str(exc)

    @app.get("/health", response_model=None)
    def health() -> dict[str, Any] | JSONResponse:
        """Return service health and model artifact loading status."""
        if model is None or FeaturePayload is None:
            return _error_response(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message="Model artifact or metadata is not loaded.",
                details=[{"field": "model", "issue": load_error or "Failed to load model."}],
            )
        return {"status": "ok", "model_loaded": True, "model_version": model_version}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        """Return loaded model metadata, feature list, and evaluation metrics."""
        if model is None or FeaturePayload is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        return {
            "model_version": model_version,
            "model_type": metadata.get("model_type", type(model).__name__),
            "random_seed": metadata.get("random_seed"),
            "training_target_clip_upper": clip_upper,
            "feature_count": len(feature_names),
            "features": feature_names,
            "metrics": metadata.get("metrics", {}),
        }

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict_single(payload: FeaturePayload) -> dict[str, Any]:  # type: ignore[valid-type]
        """Predict RUL, risk tier, and top feature for a single engine record."""
        return _predict_many([payload.model_dump()])[0]

    @app.post("/predict/batch", dependencies=[Depends(require_api_key)])
    def predict_batch(payloads: list[FeaturePayload]) -> list[dict[str, Any]]:  # type: ignore[valid-type]
        """Predict RUL, risk tier, and top feature for a batch of engine records."""
        if not payloads:
            raise HTTPException(status_code=422, detail="Batch request must contain at least one record.")
        if len(payloads) > get_max_batch_size():
            raise ApiError(413, "PAYLOAD_TOO_LARGE", f"Batch exceeds {get_max_batch_size()} records.")
        return _predict_many([item.model_dump() for item in payloads])

    def _result_for(payload_dict: dict[str, float], pred_val: float, row_df: pd.DataFrame) -> dict[str, Any]:
        """Build the response dict for one record from its predicted RUL."""
        assessment = classify_rul(pred_val, green_min=green_min, yellow_min=yellow_min)
        return {
            "predicted_rul": round(pred_val, 2),
            "uncertainty_band": compute_uncertainty_band(pred_val, rmse),
            "risk_tier": assessment["risk_tier"],
            "recommended_action": assessment["recommended_action"],
            "most_important_feature": get_top_feature_for_row(model, feature_names, row_df),
            "warnings": collect_range_warnings(payload_dict, training_bounds),
            "model_version": model_version,
            "advisory_note": (
                f"Advisory estimate only; targets clipped at {clip_upper} cycles "
                f"(saturation near {clip_upper})."
            ),
        }

    def _predict_many(payload_dicts: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Predict a list of records with a single model call."""
        if model is None or FeaturePayload is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        batch_df = pd.DataFrame(payload_dicts)[feature_names]
        preds = model.predict(batch_df)
        return [
            _result_for(p, float(v), batch_df.iloc[[i]])
            for i, (p, v) in enumerate(zip(payload_dicts, preds))
        ]

    return app


app = create_app()
