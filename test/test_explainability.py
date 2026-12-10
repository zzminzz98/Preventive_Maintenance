import numpy as np
import pandas as pd

from src.explainability import (
    get_top_contributing_features,
    normalize_weights_to_percentages,
)


class StubForest:
    feature_importances_ = np.array([0.10, 0.55, 0.25, 0.10])


def test_normalize_weights_to_percentages():
    pcts = normalize_weights_to_percentages([2.0, 6.0, 2.0])
    assert np.isclose(pcts.sum(), 100.0)
    assert np.allclose(pcts, [20.0, 60.0, 20.0])


def test_top_3_features_with_percentages():
    features = ["sensor_2", "sensor_11", "sensor_4", "sensor_9"]
    row = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=features)

    top3 = get_top_contributing_features(StubForest(), features, row_df=row, top_k=3)
    assert len(top3) == 3
    assert top3[0]["feature"] == "sensor_11"
    assert top3[0]["share_pct"] == 55.0
    assert top3[1]["feature"] == "sensor_4"
    assert top3[1]["share_pct"] == 25.0
    assert "share_pct" in top3[2]