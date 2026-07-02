from __future__ import annotations

import logging
import statistics
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from cvinferbench.backends.base import Detection
from cvinferbench.backends.factory import create_backend
from cvinferbench.core.config import BenchmarkConfig, ModelConfig
from cvinferbench.core.system import collect_system_info
from cvinferbench.core.timer import cuda_timer_if_available
from cvinferbench.data.images import iter_batches
from cvinferbench.metrics.coco import evaluate_coco, to_coco_results
from cvinferbench.metrics.detection import approximate_map
from cvinferbench.utils.fs import append_jsonl, ensure_dir, write_json

LOGGER = logging.getLogger(__name__)


def percentile(values: Iterable[float], q: int) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def _run_warmup(config: BenchmarkConfig, model: ModelConfig, batch_size: int, backend: Any) -> None:
    warmup_batches = iter_batches(config.dataset, batch_size=batch_size, seed=config.run.seed)
    for idx, batch in enumerate(warmup_batches):
        backend.infer(batch.images, batch.image_ids)
        backend.synchronize()
        if idx + 1 >= config.run.warmup_iterations:
            break


def _benchmark_one(config: BenchmarkConfig, model: ModelConfig, batch_size: int, out_dir: Path) -> dict[str, Any]:
    backend = create_backend(model, config.run.device)
    backend.load()
    LOGGER.info("Benchmarking model=%s backend=%s precision=%s batch=%s", model.name, model.backend, model.precision, batch_size)

    _run_warmup(config, model, batch_size, backend)

    latencies_ms: list[float] = []
    total_images = 0
    predictions: list[Detection] = []
    references: dict[int, list[dict[str, float | int]]] = {}

    for idx, batch in enumerate(iter_batches(config.dataset, batch_size=batch_size, seed=config.run.seed + 1)):
        with cuda_timer_if_available(config.run.device) as timer:
            output = backend.infer(batch.images, batch.image_ids)
            backend.synchronize()
        latencies_ms.append(timer.elapsed_ms)
        total_images += len(batch.image_ids)
        predictions.extend(output.detections)
        references.update(batch.references)
        if idx + 1 >= config.run.benchmark_iterations:
            break

    backend.close()

    total_latency_s = sum(latencies_ms) / 1000.0
    throughput = total_images / total_latency_s if total_latency_s > 0 else float("nan")

    if config.dataset.annotation_path:
        coco_results_path = out_dir / f"{model.name}_{model.precision}_b{batch_size}_coco_predictions.json"
        to_coco_results(predictions, coco_results_path)
        metrics = evaluate_coco(config.dataset.annotation_path, coco_results_path)
        map_value = metrics["map_50_95"]
    else:
        metrics = {"map_approx": approximate_map(predictions, references)}
        map_value = metrics["map_approx"]

    latency_percentiles = {
        f"p{q}_latency_ms": percentile(latencies_ms, q) for q in config.report.latency_percentiles
    }

    row: dict[str, Any] = {
        "run_name": config.run.name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": model.name,
        "backend": model.backend,
        "precision": model.precision,
        "task": model.task,
        "batch_size": batch_size,
        "images": total_images,
        "iterations": len(latencies_ms),
        "mean_latency_ms": statistics.fmean(latencies_ms) if latencies_ms else float("nan"),
        "min_latency_ms": min(latencies_ms) if latencies_ms else float("nan"),
        "max_latency_ms": max(latencies_ms) if latencies_ms else float("nan"),
        "throughput_img_s": throughput,
        "map": map_value,
        "model_path": model.model_path,
        "metrics": metrics,
        **latency_percentiles,
    }
    return row


def run_benchmark(config: BenchmarkConfig, out_dir: str | Path) -> Path:
    out_path = ensure_dir(out_dir)
    results_path = out_path / "results.jsonl"
    if results_path.exists():
        results_path.unlink()

    write_json(out_path / "system.json", collect_system_info())
    write_json(
        out_path / "resolved_config.json",
        {
            "run": asdict(config.run),
            "dataset": asdict(config.dataset),
            "models": [asdict(m) for m in config.models],
            "report": asdict(config.report),
        },
    )

    for model in config.models:
        for batch_size in model.batch_sizes:
            row = _benchmark_one(config, model, batch_size, out_path)
            append_jsonl(results_path, row)

    return results_path
