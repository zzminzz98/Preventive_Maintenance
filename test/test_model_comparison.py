import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model_comparison import (
    CRITICAL_RUL_THRESHOLD,
    compare_models_group_kfold,
    format_model_comparison_table,
    prepare_rul_dataset,
)


def test_identical_group_kfold_comparison():
    rng = np.random.default_rng(42)
    rows = []
    for unit in range(1, 13):
        max_cycles = 40 + unit * 15  # produces RUL both > 125 and <= 125
        for cycle in range(1, max_cycles + 1):
            rul = float(max(0.0, max_cycles - cycle))
            s1 = float(500.0 + cycle * 0.4 + rng.normal(0.0, 1.5))
            s2 = float(1500.0 - rul * 0.5 + rng.normal(0.0, 2.5))
            rows.append(
                {
                    "unit_number": unit,
                    "cycle": cycle,
                    "sensor_1": s1,
                    "sensor_2": s2,
                    "rul": rul,
                }
            )

    df = pd.DataFrame(rows)
    assert (y := df["rul"]).gt(CRITICAL_RUL_THRESHOLD).any()
    assert y.le(CRITICAL_RUL_THRESHOLD).any()

    X, y, groups = prepare_rul_dataset(df)
    assert "unit_number" not in X.columns
    assert "cycle" not in X.columns
    assert "rul" not in X.columns

    fast_models = {
        "RandomForest": RandomForestRegressor(n_estimators=20, random_state=42, n_jobs=-1),
        "MLPRegressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        max_iter=1000,
                        tol=1e-2,
                        n_iter_no_change=15,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        res = compare_models_group_kfold(
            X,
            y,
            groups,
            models=fast_models,
            n_splits=5,
            crit_threshold=CRITICAL_RUL_THRESHOLD,
        )

    assert set(res.keys()) == {"RandomForest", "MLPRegressor"}
    for model_res in res.values():
        full_m = model_res["full"]
        crit_m = model_res["critical"]
        assert {"rmse", "mae", "r2"} <= set(full_m.keys())
        assert {"rmse", "mae", "r2"} <= set(crit_m.keys())
        assert (full_m["rmse"], full_m["mae"], full_m["r2"]) != (
            crit_m["rmse"],
            crit_m["mae"],
            crit_m["r2"],
        )

    table = format_model_comparison_table(res)
    print("\n" + table)
    assert "RandomForest" in table and "MLPRegressor" in table