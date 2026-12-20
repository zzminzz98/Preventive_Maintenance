from fastapi.testclient import TestClient
import numpy as np

from src.api import create_app
from src.benchmark_latency import (
    benchmark_client_workload,
    format_latency_report,
    summarize_latencies_ms,
    write_latency_report,
)


class FastStubModel:
    def predict(self, df):
        return np.full(len(df), 85.0, dtype=float)


def test_summarize_latencies_ms():
    stats = summarize_latencies_ms([10.0, 20.0, 30.0, 40.0])
    assert stats["mean_ms"] == 25.0
    assert stats["median_ms"] == 25.0
    assert stats["max_ms"] == 40.0


def test_benchmark_single_and_100_batch_writes_report(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pkl"
    meta_file = tmp_path / "metadata.json"
    model_file.write_text("stub", encoding="utf-8")
    meta_file.write_text('{"model_version": "1.0.0", "features": ["s_1"]}', encoding="utf-8")

    monkeypatch.setattr("src.api.joblib.load", lambda _: FastStubModel())
    app = create_app(model_path=model_file, metadata_path=meta_file)
    client = TestClient(app)

    single = {"s_1": 12.5}
    batch_100 = [{"s_1": float(i)} for i in range(100)]

    summary = benchmark_client_workload(client, single, batch_100, runs=3, warmup=1)
    assert "single_1_engine" in summary
    assert "batch_100_engines" in summary

    report_file = tmp_path / "latency_benchmark.txt"
    write_latency_report(format_latency_report(summary), report_file)
    assert report_file.exists()
    text = report_file.read_text(encoding="utf-8")
    assert "single_1_engine" in text and "batch_100_engines" in text