from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CRITICAL_RUL_THRESHOLD: float = 125.0


def _compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float | int]:
    """Compute RMSE, MAE, and R2 for a slice, safely handling tiny slices."""
    n_samples = int(len(y_true))
    if n_samples == 0:
        return {
            "n_samples": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
        }

    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if n_samples >= 2 else float("nan")
    return {
        "n_samples": n_samples,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def evaluate_full_and_critical(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    crit_threshold: float = CRITICAL_RUL_THRESHOLD,
) -> dict[str, dict[str, float | int]]:
    """Evaluate all predictions ('full') and critical zone (y_true <= crit_threshold)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    full_metrics = _compute_regression_metrics(y_true_arr, y_pred_arr)

    crit_mask = y_true_arr <= crit_threshold
    crit_metrics = _compute_regression_metrics(
        y_true_arr[crit_mask], y_pred_arr[crit_mask]
    )

    return {
        "full": full_metrics,
        "critical": crit_metrics,
    }


def prepare_rul_dataset(
    df: pd.DataFrame,
    target_col: str = "rul",
    group_col: str = "unit_number",
    extra_drop_cols: Sequence[str] = ("cycle",),
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Extract feature matrix X, target y, and engine groups matching train.py."""
    drop_set = {target_col, group_col, *extra_drop_cols}
    feature_cols = [col for col in df.columns if col not in drop_set]
    if not feature_cols:
        raise ValueError("No feature columns remaining after dropping non-feature columns.")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    groups = df[group_col].copy()
    return X, y, groups


def build_default_comparison_models(random_state: int = 42) -> dict[str, Any]:
    """Create Random Forest baseline and scaled MLP regressor with fixed seed."""
    rf_model = RandomForestRegressor(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
    )
    mlp_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    max_iter=1000,
                    tol=1e-2,
                    n_iter_no_change=15,
                    early_stopping=True,
                    validation_fraction=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return {
        "RandomForest": rf_model,
        "MLPRegressor": mlp_pipeline,
    }


def compare_models_group_kfold(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    models: dict[str, Any] | None = None,
    n_splits: int = 5,
    crit_threshold: float = CRITICAL_RUL_THRESHOLD,
    random_state: int = 42,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Evaluate candidate models on identical GroupKFold splits and return metrics."""
    model_map = (
        build_default_comparison_models(random_state=random_state)
        if models is None
        else models
    )
    y_arr = np.asarray(y, dtype=float)
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y_arr, groups=groups))

    results: dict[str, dict[str, dict[str, float | int]]] = {}
    for model_name, estimator in model_map.items():
        oof_preds = np.zeros_like(y_arr)
        for train_idx, val_idx in splits:
            fold_est = clone(estimator)
            fold_est.fit(X.iloc[train_idx], y_arr[train_idx])
            oof_preds[val_idx] = fold_est.predict(X.iloc[val_idx])

        results[model_name] = evaluate_full_and_critical(
            y_arr, oof_preds, crit_threshold=crit_threshold
        )

    return results


def format_model_comparison_table(
    results: dict[str, dict[str, dict[str, float | int]]]
) -> str:
    """Format side-by-side GroupKFold comparison metrics for full and critical slices."""
    name_width = max([len("Model")] + [len(name) for name in results])
    header = f"{'Model':<{name_width}} | Slice    | RMSE    | MAE     | R2"
    divider = f"{'-' * name_width}-|----------|---------|---------|--------"
    lines = [header, divider]
    for model_name, slices in results.items():
        for slice_name in ("full", "critical"):
            m = slices[slice_name]
            lines.append(
                f"{model_name:<{name_width}} | {slice_name:<8} | "
                f"{float(m['rmse']):>7.3f} | {float(m['mae']):>7.3f} | {float(m['r2']):>7.3f}"
            )
    return "\n".join(lines)