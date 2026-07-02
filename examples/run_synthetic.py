from __future__ import annotations

from pathlib import Path

from cvinferbench.core.benchmark import run_benchmark
from cvinferbench.core.config import load_config
from cvinferbench.reports.generator import generate_report


if __name__ == "__main__":
    config = load_config("configs/synthetic_benchmark.yaml")
    out = Path("runs/example-synthetic")
    results = run_benchmark(config, out)
    generate_report(results, out)
    print(f"Artifacts written to: {out}")
