from typing import Any

import numpy as np
import pandas as pd


def compute_reference_stats(df: pd.DataFrame, features: list[str]) -> dict[str, dict[str, float]]:
    """Compute per-feature reference mean and std from training data."""
    stats: dict[str, dict[str, float]] = {}
    for feat in features:
        col = pd.to_numeric(df[feat], errors="coerce").dropna()
        mean_val = float(col.mean()) if len(col) else 0.0
        std_val = float(col.std(ddof=0)) if len(col) else 1.0
        stats[feat] = {"mean": mean_val, "std": std_val if std_val > 1e-9 else 1.0}
    return stats


def evaluate_feature_drift(
    incoming_df: pd.DataFrame,
    reference_stats: dict[str, dict[str, float]],
    features: list[str],
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    """Flag features whose incoming mean shifts beyond z_threshold standard deviations."""
    flagged: list[dict[str, Any]] = []
    warnings: list[str] = []

    for feat in features:
        if feat not in incoming_df.columns or feat not in reference_stats:
            continue
        ref = reference_stats[feat]
        ref_mean = float(ref.get("mean", 0.0))
        ref_std = float(ref.get("std", 1.0))
        if ref_std <= 1e-9:
            ref_std = 1.0

        col = pd.to_numeric(incoming_df[feat], errors="coerce").dropna()
        if len(col) == 0:
            continue
        cur_mean = float(col.mean())
        z_shift = abs(cur_mean - ref_mean) / ref_std

        if z_shift > z_threshold:
            entry = {
                "feature": feat,
                "ref_mean": round(ref_mean, 4),
                "cur_mean": round(cur_mean, 4),
                "z_shift": round(z_shift, 4),
                "threshold": z_threshold,
            }
            flagged.append(entry)
            warnings.append(
                f"Drift flagged on {feat}: mean shifted by {z_shift:.2f} sigma (threshold {z_threshold})."
            )

    return {
        "drift_detected": len(flagged) > 0,
        "flagged_features": flagged,
        "warnings": warnings,
    }