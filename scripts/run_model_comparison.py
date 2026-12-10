"""Run the Random Forest vs MLP comparison on the real FD001 training data.

Usage (from the repository root):
    python scripts/run_model_comparison.py [--db cmapss.db] [--table train_fd001_w_rul]

The script refuses to report results unless the Random Forest reproduces the
Capstone I cross-validated RMSE, which guards against leakage and mis-scoring.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_comparison import (  # noqa: E402
    CRITICAL_RUL_THRESHOLD,
    _compute_regression_metrics,
    build_default_comparison_models,
    prepare_rul_dataset,
)

REFERENCE_RF_RMSE = {5: 18.89, 10: 18.53}  # Capstone I mean-of-fold RMSE
TOLERANCE = 1.0
EXPECTED_FEATURES = 24  # 3 operating settings + 21 sensors (adjust if different)


def run(db: str, table: str, n_splits: int) -> pd.DataFrame:
    """Evaluate both models on identical folds and return mean +/- SD per metric."""
    with sqlite3.connect(db) as conn:
        df = pd.read_sql(f"SELECT * FROM {table}", conn)
    X, y, groups = prepare_rul_dataset(df)

    print(f"Rows: {len(df):,}  Engines: {groups.nunique()}  Features: {X.shape[1]}")
    print("Feature columns:", list(X.columns))
    print(f"Target range: {y.min():.0f} to {y.max():.0f}")
    if y.max() > CRITICAL_RUL_THRESHOLD:
        raise RuntimeError("Training target is not clipped at 125: check the source table.")
    if X.shape[1] != EXPECTED_FEATURES:
        print(f"WARNING: expected {EXPECTED_FEATURES} features, found {X.shape[1]}. "
              "Look for leaking columns (for example unclipped RUL, max cycle).")

    y_arr = y.to_numpy(dtype=float)
    splits = list(GroupKFold(n_splits=n_splits).split(X, y_arr, groups=groups))
    for tr, va in splits:  # no engine may appear on both sides of a fold
        assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[va]))

    rows = []
    for name, estimator in build_default_comparison_models().items():
        fold_metrics = []
        for tr, va in splits:
            model = clone(estimator).fit(X.iloc[tr], y_arr[tr])
            fold_metrics.append(_compute_regression_metrics(y_arr[va], model.predict(X.iloc[va])))
        frame = pd.DataFrame(fold_metrics)
        rows.append({
            "Model": name,
            "RMSE": f"{frame.rmse.mean():.2f} +/- {frame.rmse.std():.2f}",
            "MAE": f"{frame.mae.mean():.2f} +/- {frame.mae.std():.2f}",
            "R2": f"{frame.r2.mean():.3f} +/- {frame.r2.std():.3f}",
            "_rmse": frame.rmse.mean(),
        })

    out = pd.DataFrame(rows)
    rf_rmse = float(out.loc[out.Model == "RandomForest", "_rmse"].iloc[0])
    ref = REFERENCE_RF_RMSE.get(n_splits)
    if ref is not None and abs(rf_rmse - ref) > TOLERANCE:
        raise RuntimeError(
            f"Random Forest RMSE {rf_rmse:.2f} does not reproduce the Capstone I value "
            f"{ref:.2f}. Do not report these results; check features and scoring."
        )
    return out.drop(columns="_rmse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="cmapss.db")
    parser.add_argument("--table", default="train_fd001_w_rul")
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()
    print(run(args.db, args.table, args.splits).to_string(index=False))