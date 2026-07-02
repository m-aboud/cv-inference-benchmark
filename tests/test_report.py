from __future__ import annotations

from pathlib import Path

from cvinferbench.core.benchmark import run_benchmark
from cvinferbench.core.config import load_config
from cvinferbench.reports.generator import generate_report


def test_synthetic_benchmark_and_report(tmp_path: Path) -> None:
    config = load_config("configs/synthetic_benchmark.yaml")
    config.run.warmup_iterations = 1
    config.run.benchmark_iterations = 2
    config.dataset.limit = 4
    config.models = config.models[:1]
    config.models[0].batch_sizes = [1]
    results = run_benchmark(config, tmp_path)
    artifacts = generate_report(results, tmp_path)
    assert results.exists()
    assert artifacts["csv"].exists()
    assert artifacts["markdown"].exists()
