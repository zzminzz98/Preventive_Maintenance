import math
from typing import Any
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator


def build_feature_schema(
    feature_names: list[str],
    bounds: dict[str, tuple[float, float]] | None = None,
) -> type[BaseModel]:
    """Create a strict feature payload model from ordered feature names."""
    bounds = bounds or {}
    field_definitions: dict[str, tuple[Any, Any]] = {}
    validators: dict[str, Any] = {}

    for name in feature_names:
        low, high = bounds.get(name, (-1e9, 1e9))
        field_definitions[name] = (float, Field(...))

        def _make_validator(field_name: str, min_val: float, max_val: float):
            @field_validator(field_name, mode="before")
            @classmethod
            def _check_value(cls, v: Any) -> float:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError("Must be a numeric value.")
                val = float(v)
                if not math.isfinite(val):
                    raise ValueError("Must be a finite number.")
                if val < min_val or val > max_val:
                    raise ValueError(f"Must be within [{min_val}, {max_val}].")
                return val

            return _check_value

        validators[f"validate_{name}"] = _make_validator(name, low, high)

    return create_model(
        "PredictionFeatures",
        __config__=ConfigDict(extra="forbid"),
        __validators__=validators,
        **field_definitions,
    )


def register_validation_handler(app: FastAPI) -> None:
    """Return a concise, safe 422 response without echoing raw inputs."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Format Pydantic request validation errors into a structured 422 JSON response."""
        details = []
        for err in exc.errors():
            loc = [str(part) for part in err.get("loc", ()) if part != "body"]
            field_name = ".".join(loc) if loc else "payload"
            err_type = err.get("type", "")
            if err_type == "extra_forbidden":
                issue = "Unexpected field is not permitted."
            elif err_type == "missing":
                issue = "Required field is missing."
            else:
                msg = str(err.get("msg", "Invalid field value."))
                issue = msg.replace("Value error, ", "")
            details.append({"field": field_name, "issue": issue})

        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request input failed validation.",
                    "details": details,
                }
            },
        )