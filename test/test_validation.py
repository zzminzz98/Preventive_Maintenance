from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from src.validation import build_feature_schema, register_validation_handler


def make_client() -> TestClient:
    app = FastAPI()
    register_validation_handler(app)
    PayloadModel = build_feature_schema(["sensor_11", "s_2"], bounds={"sensor_11": (45.0, 50.0)})

    @app.post("/predict")
    def predict(payload: PayloadModel):
        return {"ok": True, "data": payload.model_dump()}

    return TestClient(app)


def test_valid_payload_passes():
    client = make_client()
    res = client.post("/predict", json={"sensor_11": 47.5, "s_2": 642.0})
    assert res.status_code == 200
    assert res.json()["ok"] is True


@pytest.mark.parametrize(
    "bad_payload,expected_field",
    [
        ({"s_2": 642.0}, "sensor_11"),                     # missing
        ({"sensor_11": 47.5, "s_2": 642.0, "extra": 1}, "extra"),  # extra
        ({"sensor_11": "high", "s_2": 642.0}, "sensor_11"), # non-numeric
        ({"sensor_11": 999.0, "s_2": 642.0}, "sensor_11"), # out-of-range
    ],
)
def test_invalid_payload_returns_422_without_leaking_input(bad_payload, expected_field):
    client = make_client()
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert any(d["field"] == expected_field for d in body["error"]["details"])
    assert "high" not in res.text