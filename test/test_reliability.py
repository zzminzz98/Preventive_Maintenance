import numpy as np
from fastapi.testclient import TestClient

from src.api import create_app


class CrashingModel:
    def predict(self, df):
        raise RuntimeError("Simulated inference crash")


def test_health_returns_503_when_model_missing(tmp_path):
    app = create_app(
        model_path=tmp_path / "missing.pkl",
        metadata_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 503
    body = res.json()
    assert body["error"]["code"] == "MODEL_UNAVAILABLE"


def test_unhandled_model_error_returns_clean_500(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pkl"
    meta_file = tmp_path / "metadata.json"
    model_file.write_text("stub", encoding="utf-8")
    meta_file.write_text('{"model_version": "1.0.0", "features": ["sensor_11"]}', encoding="utf-8")

    monkeypatch.setattr("src.api.joblib.load", lambda _: CrashingModel())
    app = create_app(model_path=model_file, metadata_path=meta_file)
    client = TestClient(app, raise_server_exceptions=False)

    res = client.post("/predict", json={"sensor_11": 47.5})
    assert res.status_code == 500
    body = res.json()
    assert body["error"]["code"] == "INTERNAL_ERROR"
    assert "Simulated inference crash" not in res.text