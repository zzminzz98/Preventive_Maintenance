from fastapi.testclient import TestClient
import numpy as np

from src.api import create_app


class StubModel:
    def predict(self, df):
        return np.full(len(df), 80.0, dtype=float)


def _make_client(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pkl"
    meta_file = tmp_path / "metadata.json"
    model_file.write_text("stub", encoding="utf-8")
    meta_file.write_text('{"model_version": "1.0.0", "features": ["s_1"]}', encoding="utf-8")
    monkeypatch.setattr("src.api.joblib.load", lambda _: StubModel())
    return TestClient(create_app(model_path=model_file, metadata_path=meta_file))


def test_optional_api_key_enforced_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("RUL_API_KEY", "secret-demo-key")
    client = _make_client(tmp_path, monkeypatch)

    unauthorized = client.post("/predict", json={"s_1": 10.0})
    assert unauthorized.status_code == 401

    authorized = client.post(
        "/predict",
        json={"s_1": 10.0},
        headers={"X-API-Key": "secret-demo-key"},
    )
    assert authorized.status_code == 200


def test_batch_size_limit_rejects_oversized_payload(tmp_path, monkeypatch):
    monkeypatch.delenv("RUL_API_KEY", raising=False)
    monkeypatch.setenv("RUL_MAX_BATCH_SIZE", "2")
    client = _make_client(tmp_path, monkeypatch)

    res = client.post(
        "/predict/batch",
        json=[{"s_1": 1.0}, {"s_1": 2.0}, {"s_1": 3.0}],
    )
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"