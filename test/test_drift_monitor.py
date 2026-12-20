import pandas as pd

from src.drift_monitor import compute_reference_stats, evaluate_feature_drift


def test_drift_monitor_flags_shifted_feature_only():
    train_df = pd.DataFrame(
        {
            "s_1": [10.0, 10.2, 9.8, 10.1, 9.9],
            "s_2": [50.0, 50.5, 49.5, 50.2, 49.8],
        }
    )
    refs = compute_reference_stats(train_df, ["s_1", "s_2"])

    incoming_df = pd.DataFrame(
        {
            "s_1": [25.0, 26.0, 24.5, 25.5, 25.0],  # large shift
            "s_2": [50.1, 49.9, 50.2, 50.0, 49.9],  # within normal range
        }
    )

    report = evaluate_feature_drift(incoming_df, refs, ["s_1", "s_2"], z_threshold=2.0)
    assert report["drift_detected"] is True
    assert [f["feature"] for f in report["flagged_features"]] == ["s_1"]
    assert len(report["warnings"]) == 1