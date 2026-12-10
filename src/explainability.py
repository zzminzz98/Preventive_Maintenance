from typing import Any

import numpy as np
import pandas as pd


def normalize_weights_to_percentages(weights: np.ndarray | list[float]) -> np.ndarray:
    """Convert non-negative weights into percentages summing to 100.0 (with safe fallback)."""
    arr = np.asarray(weights, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.abs(arr)
    total = float(arr.sum())
    if total <= 0.0:
        if arr.size == 0:
            return np.array([], dtype=float)
        return np.full(arr.shape, 100.0 / arr.size, dtype=float)
    return (arr / total) * 100.0


def get_top_contributing_features(
    model: Any,
    feature_names: list[str],
    row_df: pd.DataFrame | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top-k contributing features sorted descending with percentage shares."""
    if not feature_names:
        return []

    raw_weights: np.ndarray | None = None

    # Optional SHAP local explanation when available and compatible
    if row_df is not None and len(row_df) > 0:
        try:
            import shap  # type: ignore

            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(row_df[feature_names])
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                arr = arr[0, :, 0]
            elif arr.ndim == 2:
                arr = arr[0]
            raw_weights = np.abs(arr)
        except Exception:
            raw_weights = None

    if raw_weights is None:
        importances = getattr(model, "feature_importances_", None)
        if importances is not None and len(importances) == len(feature_names):
            raw_weights = np.asarray(importances, dtype=float)
        else:
            raw_weights = np.ones(len(feature_names), dtype=float)

    pcts = normalize_weights_to_percentages(raw_weights)
    k = max(1, min(int(top_k), len(feature_names)))
    ranked_idx = np.argsort(-pcts)[:k]

    return [
        {
            "feature": feature_names[int(idx)],
            "share_pct": round(float(pcts[int(idx)]), 2),
        }
        for idx in ranked_idx
    ]