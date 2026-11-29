import pandas as pd

from src.dashboard_web import (
    extract_latest_engine_rows,
    fetch_batch_predictions,
    filter_and_sort_engines,
)


def test_extract_latest_engine_rows(tmp_path):
    sample = tmp_path / "test_FD001.txt"
    # Engine 1 has cycles 1 and 2; Engine 2 has cycle 1
    rows = [
        [1, 1] + [1.0] * 24,
        [1, 2] + [2.0] * 24,
        [2, 1] + [3.0] * 24,
    ]
    pd.DataFrame(rows).to_csv(sample, sep=" ", header=False, index=False)

    latest = extract_latest_engine_rows(sample, feature_names=["sensor_11"])
    assert len(latest) == 2
    assert list(latest["unit_number"]) == [1, 2]
    assert list(latest["cycle"]) == [2, 1]
    assert list(latest["sensor_11"]) == [2.0, 3.0]


def test_fetch_batch_predictions_uses_live_api(monkeypatch):
    engine_rows = pd.DataFrame(
        {"unit_number": [1, 2], "cycle": [50, 80], "sensor_11": [47.1, 48.2]}
    )

    class DummyResp:
        def raise_for_status(self):
            return None

        def json(self):
            return [
                {
                    "predicted_rul": 40.0,
                    "risk_tier": "Red",
                    "recommended_action": "Prioritize maintenance intervention",
                    "model_version": "1.0.0",
                },
                {
                    "predicted_rul": 110.0,
                    "risk_tier": "Green",
                    "recommended_action": "Routine monitoring",
                    "model_version": "1.0.0",
                },
            ]

    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["count"] = len(json)
        return DummyResp()

    monkeypatch.setattr("src.dashboard_web.requests.post", fake_post)
    out = fetch_batch_predictions(engine_rows, ["sensor_11"], api_url="http://localhost:8000")

    assert captured["url"] == "http://localhost:8000/predict/batch"
    assert captured["count"] == 2
    assert list(out["risk_tier"]) == ["Red", "Green"]


def test_filter_and_sort_engines():
    df = pd.DataFrame(
        {
            "unit_number": [1, 2, 3],
            "predicted_rul": [110.0, 35.0, 75.0],
            "risk_tier": ["Green", "Red", "Yellow"],
        }
    )
    sorted_df = filter_and_sort_engines(df, ["Red", "Yellow", "Green"], "Risk Tier (Red -> Green)")
    assert list(sorted_df["risk_tier"]) == ["Red", "Yellow", "Green"]

    red_only = filter_and_sort_engines(df, ["Red"], "Engine ID")
    assert len(red_only) == 1
    assert red_only.iloc[0]["unit_number"] == 2