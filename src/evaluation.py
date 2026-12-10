from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

DEFAULT_REPORT_PATH = Path("model_eval_result.txt")
CRITICAL_RUL_THRESHOLD = 125.0


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series | list[float],
    y_pred: np.ndarray | pd.Series | list[float],
) -> dict[str, float | int]:
    """Compute RMSE, MAE, and R2 for a prediction array."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    n = int(len(y_t))
    if n == 0:
        return {"count": 0, "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}

    rmse = float(root_mean_squared_error(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if n >= 2 else float("nan")
    return {"count": n, "rmse": rmse, "mae": mae, "r2": r2}


def evaluate_full_and_critical(
    y_true: np.ndarray | pd.Series | list[float],
    y_pred: np.ndarray | pd.Series | list[float],
    crit_threshold: float = CRITICAL_RUL_THRESHOLD,
) -> dict[str, dict[str, float | int]]:
    """Compute overall and critical-zone (true RUL <= threshold) metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t <= crit_threshold

    return {
        "full": compute_regression_metrics(y_t, y_p),
        "critical": compute_regression_metrics(y_t[mask], y_p[mask]),
    }


def evaluate_group_kfold(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    n_splits: int,
    crit_threshold: float = CRITICAL_RUL_THRESHOLD,
) -> dict[str, dict[str, float | int]]:
    """Run out-of-fold GroupKFold evaluation for full and critical (RUL <= threshold) slices."""
    y_arr = np.asarray(y, dtype=float)
    oof_preds = np.zeros_like(y_arr, dtype=float)
    gkf = GroupKFold(n_splits=n_splits)

    for train_idx, val_idx in gkf.split(X, y_arr, groups=groups):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y_arr[train_idx])
        oof_preds[val_idx] = fold_model.predict(X.iloc[val_idx])

    return evaluate_full_and_critical(y_arr, oof_preds, crit_threshold=crit_threshold)


def check_reference_tolerance(
    actual: dict[str, dict[str, dict[str, float | int]]],
    reference_tables: dict[str, dict[str, dict[str, float]]] | None,
    atol: float = 0.5,
) -> list[str]:
    """Compare evaluated metrics against Capstone I reference values within tolerance."""
    if not reference_tables:
        return ["No reference table values supplied; skipped reference tolerance check."]

    findings: list[str] = []
    for section, slices in reference_tables.items():
        if section not in actual:
            findings.append(f"MISSING section '{section}' in actual results.")
            continue
        for slice_name, expected_metrics in slices.items():
            actual_slice = actual[section].get(slice_name, {})
            for metric_name, expected_val in expected_metrics.items():
                actual_val = actual_slice.get(metric_name)
                if actual_val is None or np.isnan(float(actual_val)):
                    findings.append(f"MISSING metric {section}.{slice_name}.{metric_name}")
                    continue
                diff = abs(float(actual_val) - float(expected_val))
                status = "PASS" if diff <= atol else "WARN (exceeds tolerance)"
                findings.append(
                    f"[{status}] {section}.{slice_name}.{metric_name}: "
                    f"actual={float(actual_val):.4f}, ref={float(expected_val):.4f}, "
                    f"diff={diff:.4f}, tol={atol}"
                )
    return findings


def format_evaluation_report(
    results: dict[str, dict[str, dict[str, float | int]]],
    tolerance_findings: list[str],
) -> str:
    """Render evaluation metrics and Capstone I comparison into readable report text."""
    lines: list[str] = [
        "=== NASA C-MAPSS FD001 Expanded Evaluation Report (FR-07) ===",
        "",
    ]
    for section, slices in results.items():
        lines.append(f"[{section}]")
        for slice_name, metrics in slices.items():
            lines.append(
                f"  {slice_name} (n={metrics['count']}): "
                f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}"
            )
        lines.append("")

    lines.append("[Capstone I Tables 2 & 3 Tolerance Check]")
    for item in tolerance_findings:
        lines.append(f"  - {item}")
    lines.append("")
    return "\n".join(lines)


def write_evaluation_report(report_text: str, output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Write formatted evaluation report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return output_path