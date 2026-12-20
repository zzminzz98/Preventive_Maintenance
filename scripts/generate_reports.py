"""Generate the real evidence reports for FR-07 and NFR-01.

Usage (from the repository root, with the venv active):
    python scripts/generate_reports.py [--db cmapss.db] [--table train_fd001_w_rul]

Writes:
    model_eval_result.txt            (5- and 10-fold GroupKFold, full and critical slices)
    reports/latency_benchmark.txt    (1-engine and 100-engine latency, in-process API)
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark_latency import (  # noqa: E402
    benchmark_client_workload,
    format_latency_report,
    write_latency_report,
)
from src.evaluation import (  # noqa: E402
    check_reference_tolerance,
    evaluate_group_kfold,
    format_evaluation_report,
    write_evaluation_report,
)
from src.model_comparison import (  # noqa: E402
    build_default_comparison_models,
    prepare_rul_dataset,
)

CMAPSS_COLUMNS = (
    ["unit_number", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
# Capstone I cross-validated RMSE (mean of folds); pooled out-of-fold RMSE can differ slightly.
REFERENCE = {
    "cv_5fold": {"full": {"rmse": 18.89}},
    "cv_10fold": {"full": {"rmse": 18.53}},
}


def run_evaluation(db: str, table: str) -> None:
    """Run 5- and 10-fold GroupKFold evaluation and write model_eval_result.txt."""
    with sqlite3.connect(db) as conn:
        df = pd.read_sql(f"SELECT * FROM {table}", conn)
    X, y, groups = prepare_rul_dataset(df)
    if float(y.max()) > 125:
        raise RuntimeError("Training target is not clipped at 125; check the source table.")
    model = build_default_comparison_models()["RandomForest"]

    results = {}
    for k in (5, 10):
        print(f"Evaluating RandomForest with {k}-fold GroupKFold ...")
        results[f"cv_{k}fold"] = evaluate_group_kfold(model, X, y, groups, n_splits=k)

    findings = check_reference_tolerance(results, REFERENCE, atol=0.5)
    report = format_evaluation_report(results, findings)
    report += (
        "\nNote: training labels are clipped at 125, so every cross-validation label is <= 125 "
        "and the critical slice equals the full slice by construction.\n"
    )
    path = write_evaluation_report(report)
    print(report)
    print(f"Wrote {path}")


def run_latency(test_file: str, runs: int) -> None:
    """Benchmark the real model through the in-process API and write the latency report."""
    from fastapi.testclient import TestClient

    os.environ.pop("RUL_API_KEY", None)  # benchmark the open API, not the key check
    from src.api import create_app

    app = create_app()
    client = TestClient(app)
    health = client.get("/health")
    if health.status_code != 200:
        raise RuntimeError(f"API model not loaded: {health.text}")
    features = client.get("/model-info").json()["features"]

    raw = pd.read_csv(test_file, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    latest = raw.loc[raw.groupby("unit_number")["cycle"].idxmax()].sort_values("unit_number")
    rows = latest[features].head(100).to_dict(orient="records")
    if len(rows) != 100:
        raise RuntimeError(f"Expected 100 engines, found {len(rows)}.")

    summary = benchmark_client_workload(client, rows[0], rows, runs=runs, warmup=3)
    report = format_latency_report(summary)
    report += "\nMeasured in-process with FastAPI TestClient (no network), real model, warm-up excluded.\n"
    path = write_latency_report(report)
    print(report)
    print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="cmapss.db")
    parser.add_argument("--table", default="train_fd001_w_rul")
    parser.add_argument("--test-file", default="CMAPSSData/test_FD001.txt")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    run_evaluation(args.db, args.table)
    run_latency(args.test_file, args.runs)