from datetime import datetime, timezone
from typing import Any, Callable


def build_work_order_payload(
    prediction: dict[str, Any],
    model_version: str,
    unit_number: int | str | None = None,
) -> dict[str, Any]:
    """Build a non-PII mock CMMS work-order payload for a Red-tier engine."""
    return {
        "work_order_type": "MOCK_INSPECTION_REQUEST",
        "advisory_only": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit_number": unit_number,
        "model_version": model_version,
        "predicted_rul": prediction["predicted_rul"],
        "risk_tier": prediction["risk_tier"],
        "recommended_action": prediction["recommended_action"],
        "top_features": prediction.get("top_contributing_features", []),
        "warnings": prediction.get("warnings", []),
    }


def emit_red_tier_work_orders(
    predictions: list[dict[str, Any]],
    model_version: str,
    sender: Callable[[dict[str, Any]], Any],
    unit_numbers: list[int | str | None] | None = None,
) -> list[dict[str, Any]]:
    """Emit one mock work-order payload per Red-tier engine; skip Green/Yellow."""
    emitted: list[dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        tier = str(pred.get("risk_tier", "")).strip().lower()
        if tier != "red":
            continue
        unit = unit_numbers[idx] if unit_numbers and idx < len(unit_numbers) else pred.get("unit_number")
        payload = build_work_order_payload(pred, model_version=model_version, unit_number=unit)
        sender(payload)
        emitted.append(payload)
    return emitted