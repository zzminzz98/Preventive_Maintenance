import json
from pathlib import Path
from typing import TypedDict

DEFAULT_CONFIG_PATH = Path("config/risk_thresholds.json")
DEFAULT_GREEN_MIN = 100.0
DEFAULT_YELLOW_MIN = 50.0


class RiskAssessment(TypedDict):
    risk_tier: str
    recommended_action: str


def load_thresholds(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[float, float]:
    """Load and validate green_min and yellow_min thresholds from JSON config."""
    if not config_path.exists():
        return DEFAULT_GREEN_MIN, DEFAULT_YELLOW_MIN

    data = json.loads(config_path.read_text(encoding="utf-8"))
    green_min = float(data["green_min"])
    yellow_min = float(data["yellow_min"])

    if yellow_min < 0 or green_min <= yellow_min:
        raise ValueError("Invalid risk thresholds: require 0 <= yellow_min < green_min.")

    return green_min, yellow_min


def classify_rul(
    predicted_rul: float,
    green_min: float = DEFAULT_GREEN_MIN,
    yellow_min: float = DEFAULT_YELLOW_MIN,
) -> RiskAssessment:
    """Map predicted RUL (cycles) to Green, Yellow, or Red tier and advisory action."""
    if predicted_rul >= green_min:
        return {
            "risk_tier": "Green",
            "recommended_action": "Routine monitoring",
        }
    if predicted_rul >= yellow_min:
        return {
            "risk_tier": "Yellow",
            "recommended_action": "Schedule inspection",
        }
    return {
        "risk_tier": "Red",
        "recommended_action": "Prioritize maintenance intervention",
    }