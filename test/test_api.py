import json
from fastapi.testclient import TestClient
import numpy as np

from src.api import create_app


class DummyRF:
    feature_importances_ = np.array([0.1, 0.9])

    def predict(self, df):
        return np.array([42.5 for _ in range(len(df))])


def test_endpoints_with_mock_model(tmp_path, monkeypatch):
    model_file = tmp_path / "random_forest_baseline.pkl"
    meta_dir = tmp_path / "model"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_file = meta_dir / "model_metadata.json"
    meta_file.parent.mkdir(parents=True, exist_ok=True)

    model_file.write_text("placeholder", encoding="utf-8")
    meta_file.write_text(
        json.dumps({"model_version": "1.0.0", "model_type": "RandomForestRegressor", "features": ["s_1", "sensor_11"]}),
        encoding="utf-8",
    )

    monkeypatch.setattr("src.api.joblib.load", lambda _: DummyRF())
    app = create_app(model_path=model_file, metadata_path=meta_file)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/model-info").status_code == 200

    single = client.post("/predict", json={"s_1": 1.0, "sensor_11": 47.2})
    assert single.status_code == 200
    body = single.json()
    for key in ["predicted_rul", "risk_tier", "recommended_action", "model_version", "most_important_feature"]:
        assert key in body
    assert body["risk_tier"] == "Red"

    batch = client.post("/predict/batch", json=[{"s_1": 1.0, "sensor_11": 47.2}, {"s_1": 2.0, "sensor_11": 48.0}])
    assert batch.status_code == 200
    assert len(batch.json()) == 2