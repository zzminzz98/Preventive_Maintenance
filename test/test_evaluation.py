import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.evaluation import (
    check_reference_tolerance,
    compute_regression_metrics,
    evaluate_full_and_critical,
    evaluate_group_kfold,
    format_evaluation_report,
    write_evaluation_report,
)


def test_full_and_critical_slice_metrics():
    y_true = np.array([150.0, 125.0, 80.0, 20.0])
    y_pred = np.array([130.0, 115.0, 70.0, 30.0])

    out = evaluate_full_and_critical(y_true, y_pred, crit_threshold=125.0)
    assert out["full"]["count"] == 4
    assert out["critical"]["count"] == 3
    crit_only = compute_regression_metrics([125.0, 80.0, 20.0], [115.0, 70.0, 30.0])
    assert np.isclose(out["critical"]["rmse"], crit_only["rmse"])
    assert np.isclose(out["critical"]["mae"], crit_only["mae"])


def test_group_kfold_5_and_10_and_report_output(tmp_path):
    # 10 engine units so 5-fold and 10-fold GroupKFold both work cleanly
    rows = []
    for unit in range(1, 11):
        for cycle in range(1, 6):
            rul = float(140 - unit * 10 - cycle)
            rows.append({"unit_number": unit, "f1": float(unit + cycle), "rul": rul})
    df = pd.DataFrame(rows)
    X = df[["f1"]]
    y = df["rul"]
    groups = df["unit_number"]

    model = DummyRegressor(strategy="mean")
    res_5 = evaluate_group_kfold(model, X, y, groups, n_splits=5)
    res_10 = evaluate_group_kfold(model, X, y, groups, n_splits=10)

    assert "rmse" in res_5["full"] and "mae" in res_5["critical"] and "r2" in res_5["critical"]
    assert "rmse" in res_10["full"] and "mae" in res_10["critical"] and "r2" in res_10["critical"]

    all_results = {
        "test_set": evaluate_full_and_critical(y, y - 2.0),
        "group_kfold_5": res_5,
        "group_kfold_10": res_10,
    }
    findings = check_reference_tolerance(
        all_results,
        reference_tables={"test_set": {"full": {"mae": 2.0}}},
        atol=0.01,
    )
    assert any("[PASS]" in f for f in findings)

    report_path = tmp_path / "model_eval_result.txt"
    text = format_evaluation_report(all_results, findings)
    write_evaluation_report(text, report_path)

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "group_kfold_5" in content
    assert "group_kfold_10" in content
    assert "critical" in content