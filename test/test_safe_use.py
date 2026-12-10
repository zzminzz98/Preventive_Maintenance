from fastapi.testclient import TestClient
import numpy as np

from src.api import create_app


class DummyModel:
    feature_importances_ = np.array([0.8, 0.2])

    def predict(self, df):
        return np.array([124.0 for _ in range(len(df))])


def test_prediction_includes_uncertainty_saturation_and_range_warning(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pkl"
    meta_file = tmp_path / "metadata.json"
    model_file.write_text("stub", encoding="utf-8")
    meta_file.write_text(
        """
        {
          "model_version": "1.0.0",
          "model_type": "RandomForestRegressor",
          "features": ["s_1", "s_2"],
          "training_target_clip_upper": 125,
          "training_bounds": {"s_1": [0.0, 10.0], "s_2": [0.0, 100.0]},
          "metrics": {"cv_5fold_crit_rmse": 17.5}
        }
        """,
        encoding="utf-8",
    )

    monkeypatch.setattr("src.api.joblib.load", lambda _: DummyModel())
    app = create_app(model_path=model_file, metadata_path=meta_file)
    client = TestClient(app)

    res = client.post("/predict", json={"s_1": 25.0, "s_2": 50.0})
    assert res.status_code == 200
    body = res.json()
    assert "uncertainty_band" in body
    assert body["uncertainty_band"]["plus_minus_cycles"] == 17.5
    assert "most_important_feature" in body
    assert "125" in body["advisory_note"]
    assert any("s_1" in w for w in body["warnings"])