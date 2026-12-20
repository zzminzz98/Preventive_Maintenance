from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import requests

DEFAULT_LATENCY_REPORT_PATH = Path("reports/latency_benchmark.txt")


def summarize_latencies_ms(samples_ms: list[float]) -> dict[str, float]:
    """Compute count, mean, median, p95, and max latency in milliseconds."""
    if not samples_ms:
        return {
            "count": 0.0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "count": float(arr.size),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def benchmark_client_workload(
    client: TestClient,
    single_payload: dict[str, float],
    batch_payload_100: list[dict[str, float]],
    runs: int = 10,
    warmup: int = 2,
) -> dict[str, dict[str, float]]:
    """Benchmark /predict (single) and /predict/batch (100 engines) via TestClient."""
    for _ in range(max(0, warmup)):
        client.post("/predict", json=single_payload)
        client.post("/predict/batch", json=batch_payload_100)

    single_times: list[float] = []
    batch_times: list[float] = []

    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        r1 = client.post("/predict", json=single_payload)
        t1 = time.perf_counter()
        assert r1.status_code == 200
        single_times.append((t1 - t0) * 1000.0)

        t2 = time.perf_counter()
        r100 = client.post("/predict/batch", json=batch_payload_100)
        t3 = time.perf_counter()
        assert r100.status_code == 200
        batch_times.append((t3 - t2) * 1000.0)

    return {
        "single_1_engine": summarize_latencies_ms(single_times),
        "batch_100_engines": summarize_latencies_ms(batch_times),
    }


def benchmark_live_api(
    base_url: str,
    single_payload: dict[str, float],
    batch_payload_100: list[dict[str, float]],
    runs: int = 10,
    warmup: int = 2,
    timeout_sec: float = 15.0,
) -> dict[str, dict[str, float]]:
    """Benchmark live running FastAPI server for single and 100-engine batch calls."""
    url_single = f"{base_url.rstrip('/')}/predict"
    url_batch = f"{base_url.rstrip('/')}/predict/batch"

    for _ in range(max(0, warmup)):
        requests.post(url_single, json=single_payload, timeout=timeout_sec)
        requests.post(url_batch, json=batch_payload_100, timeout=timeout_sec)

    single_times: list[float] = []
    batch_times: list[float] = []

    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        r1 = requests.post(url_single, json=single_payload, timeout=timeout_sec)
        t1 = time.perf_counter()
        r1.raise_for_status()
        single_times.append((t1 - t0) * 1000.0)

        t2 = time.perf_counter()
        r100 = requests.post(url_batch, json=batch_payload_100, timeout=timeout_sec)
        t3 = time.perf_counter()
        r100.raise_for_status()
        batch_times.append((t3 - t2) * 1000.0)

    return {
        "single_1_engine": summarize_latencies_ms(single_times),
        "batch_100_engines": summarize_latencies_ms(batch_times),
    }


def format_latency_report(summary: dict[str, dict[str, float]]) -> str:
    """Format benchmark latency statistics into human-readable report text."""
    lines = ["=== Latency Benchmark Summary (NFR-01) ==="]
    for workload, stats in summary.items():
        lines.append(
            f"{workload} (n={int(stats['count'])}): "
            f"mean={stats['mean_ms']} ms, median={stats['median_ms']} ms, "
            f"p95={stats['p95_ms']} ms, max={stats['max_ms']} ms"
        )
    return "\n".join(lines)


def write_latency_report(
    report_text: str,
    output_path: Path = DEFAULT_LATENCY_REPORT_PATH,
) -> Path:
    """Write latency benchmark report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text + "\n", encoding="utf-8")
    return output_path