from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

BackendName = Literal["synthetic", "pytorch", "tensorflow", "tensorrt"]
Precision = Literal["fp32", "fp16", "int8"]
TaskName = Literal["classification", "detection", "segmentation"]


@dataclass(slots=True)
class RunConfig:
    name: str = "cv-inference-benchmark"
    seed: int = 42
    warmup_iterations: int = 10
    benchmark_iterations: int = 50
    device: str = "auto"
    num_workers: int = 0


@dataclass(slots=True)
class DatasetConfig:
    type: str = "synthetic"
    path: str | None = None
    annotation_path: str | None = None
    image_size: tuple[int, int] = (640, 640)
    limit: int = 100


@dataclass(slots=True)
class ModelConfig:
    name: str
    backend: BackendName
    task: TaskName = "detection"
    model_path: str | None = None
    precision: Precision = "fp32"
    batch_sizes: list[int] = field(default_factory=lambda: [1])
    input_name: str | None = None
    output_names: list[str] = field(default_factory=list)
    labels_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ReportConfig:
    latency_percentiles: list[int] = field(default_factory=lambda: [50, 90, 95, 99])
    primary_latency_percentile: int = 95


@dataclass(slots=True)
class BenchmarkConfig:
    run: RunConfig
    dataset: DatasetConfig
    models: list[ModelConfig]
    report: ReportConfig


def _tuple_image_size(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError("dataset.image_size must be a pair such as [640, 640]")


def load_config(path: str | Path) -> BenchmarkConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    run = RunConfig(**payload.get("run", {}))

    dataset_payload = payload.get("dataset", {})
    if "image_size" in dataset_payload:
        dataset_payload["image_size"] = _tuple_image_size(dataset_payload["image_size"])
    dataset = DatasetConfig(**dataset_payload)

    models = [ModelConfig(**item) for item in payload.get("models", [])]
    if not models:
        raise ValueError("Config must define at least one model under 'models'.")

    report = ReportConfig(**payload.get("report", {}))
    return BenchmarkConfig(run=run, dataset=dataset, models=models, report=report)
