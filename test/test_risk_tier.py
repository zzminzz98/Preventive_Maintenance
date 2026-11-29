import json
import pytest

from src.risk_tier import classify_rul, load_thresholds


@pytest.mark.parametrize(
    "rul,expected_tier",
    [
        (150.0, "Green"),
        (100.0, "Green"),  # exact green boundary
        (99.9, "Yellow"),  # just below green boundary
        (50.0, "Yellow"),  # exact yellow boundary
        (49.9, "Red"),     # just below yellow boundary
        (0.0, "Red"),
        (-5.0, "Red"),     # noisy low prediction stays Red
    ],
)
def test_classify_rul_boundaries(rul, expected_tier):
    result = classify_rul(rul)
    assert result["risk_tier"] == expected_tier
    assert isinstance(result["recommended_action"], str) and len(result["recommended_action"]) > 0


def test_load_thresholds_from_file(tmp_path):
    cfg = tmp_path / "thresholds.json"
    cfg.write_text(json.dumps({"green_min": 80.0, "yellow_min": 30.0}), encoding="utf-8")

    g_min, y_min = load_thresholds(cfg)
    assert g_min == 80.0
    assert y_min == 30.0
    assert classify_rul(80.0, g_min, y_min)["risk_tier"] == "Green"
    assert classify_rul(50.0, g_min, y_min)["risk_tier"] == "Yellow"
    assert classify_rul(29.9, g_min, y_min)["risk_tier"] == "Red"


def test_invalid_thresholds_raise_error(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text(json.dumps({"green_min": 40.0, "yellow_min": 60.0}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_thresholds(cfg)