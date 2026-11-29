import json
from pathlib import Path
from typing import Any
import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd

from src.risk_tier import classify_rul, load_thresholds
from src.validation import build_feature_schema, register_validation_handler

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


def create_app(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app = FastAPI(
        title="Turbofan RUL Decision-Support API",
        version="1.0.0",
        description="Advisory RUL predictions for NASA C-MAPSS FD001. Outputs are advisory only.",
    )
    register_validation_handler(app)

    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Format HTTPException responses into the standard error envelope."""
        code = "SERVICE_UNAVAILABLE" if exc.status_code == 503 else "REQUEST_ERROR"
        detail_msg = exc.detail if isinstance(exc.detail, str) else "Request could not be processed."
        return _error_response(
            status_code=exc.status_code,
            code=code,
            message=detail_msg,
            details=[{"field": "service", "issue": detail_msg}],
        )

    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Return a safe JSON 500 response for unhandled exceptions."""
        return _error_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An unexpected error occurred while processing the request.",
            details=[{"field": "prediction", "issue": "Inference failed safely without crashing."}],
        )

    app.add_exception_handler(Exception, unhandled_exception_handler)

    try:
        model, metadata = load_artifacts(model_path, metadata_path)
        feature_names: list[str] = list(metadata["features"])
        model_version: str = str(metadata.get("model_version", "unknown"))
        FeaturePayload = build_feature_schema(feature_names)
        green_min, yellow_min = load_thresholds()
        load_error: str | None = None
    except Exception as exc:
        model = None
        metadata = {}
        feature_names = []
        model_version = "unavailable"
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
            "training_target_clip_upper": metadata.get("training_target_clip_upper"),
            "feature_count": len(feature_names),
            "features": feature_names,
            "metrics": metadata.get("metrics", {}),
        }

    @app.post("/predict")
    def predict_single(payload: FeaturePayload) -> dict[str, Any]:  # type: ignore[valid-type]
        """Predict RUL, risk tier, and top feature for a single engine record."""
        return _predict_single(payload.model_dump())


    @app.post("/predict/batch")
    def predict_batch(payloads: list[FeaturePayload]) -> list[dict[str, Any]]:  # type: ignore[valid-type]
        """Predict RUL, risk tier, and top feature for a batch of engine records."""
        if not payloads:
                raise HTTPException(status_code=422, detail="Batch request must contain at least one record.")
        return [_predict_single(item.model_dump()) for item in payloads]


    def _predict_single(payload_dict: dict[str, float]) -> dict[str, Any]:
        if model is None or FeaturePayload is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        row_df = pd.DataFrame([payload_dict])[feature_names]
        pred_val = float(model.predict(row_df)[0])
        assessment = classify_rul(pred_val, green_min=green_min, yellow_min=yellow_min)
        top_feat = get_top_feature_for_row(model, feature_names, row_df)
        return {
            "predicted_rul": round(pred_val, 2),
            "risk_tier": assessment["risk_tier"],
            "recommended_action": assessment["recommended_action"],
            "model_version": model_version,
            "most_important_feature": top_feat,
        }

    return app


app = create_app()