# Computer Vision Inference Benchmarking Suite

[![CI](https://github.com/m-aboud/cv-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/m-aboud/cv-inference-benchmark/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-ready-76B900.svg)](https://developer.nvidia.com/cuda-zone)
[![TensorRT](https://img.shields.io/badge/TensorRT-ready-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end benchmarking framework for computer-vision inference workloads. The suite compares **throughput**, **latency**, **GPU utilization**, and **accuracy trade-offs** across **PyTorch**, **TensorFlow**, and **TensorRT** backends on CUDA-enabled GPUs.

It is designed as a portfolio-grade infrastructure/AI engineering project: reproducible configuration, clean backend abstraction, structured benchmark artifacts, and decision-ready **mAP vs. latency** reports for production model selection.

---

## Why this repo exists

Computer-vision model selection is rarely about the highest mAP alone. In production, the winning model usually balances:

- p50 / p95 / p99 latency
- frames per second and batch-size scaling
- accuracy retention after FP16 or INT8 optimization
- GPU memory usage and deployment complexity
- repeatability across drivers, devices, and inference backends

This repo gives teams a repeatable way to answer:

> “Which model/backend/precision combination gives the best accuracy-latency trade-off for our target GPU?”

---

## Key features

| Area | Capability |
|---|---|
| Backends | PyTorch, TensorFlow, TensorRT, and synthetic CI backend |
| Precision modes | FP32, FP16, INT8 experiment tracking |
| Metrics | Throughput, latency percentiles, GPU metadata, mAP hooks |
| Reports | JSONL, CSV, Markdown summary, mAP-vs-latency plot |
| Datasets | Image-folder loader, synthetic dataset, COCO-style annotation hooks |
| Reproducibility | YAML configs, pinned env templates, Dockerfile, CI tests |
| GPU tooling | NVIDIA-SMI capture, Nsight-ready command wrappers |
| Production style | Backend adapters, clean schemas, tests, Makefile, docs |

---

## Repository structure

```text
cv-inference-benchmark/
├── cvinferbench/
│   ├── backends/          # PyTorch / TensorFlow / TensorRT / synthetic adapters
│   ├── core/              # benchmark runner, timers, config, system metadata
│   ├── data/              # image and synthetic data loaders
│   ├── metrics/           # detection metrics and COCO hooks
│   ├── quantization/      # TensorRT build and calibration helpers
│   ├── reports/           # CSV, Markdown, plot generation
│   └── utils/             # logging and filesystem helpers
├── configs/               # benchmark profiles
├── docs/                  # methodology and backend notes
├── scripts/               # operational scripts
├── examples/              # runnable examples
├── tests/                 # CI-safe unit tests
├── Dockerfile             # CUDA/TensorRT-ready runtime template
├── pyproject.toml         # package metadata and tooling
└── Makefile               # common developer workflows
```

---

## Quickstart

### 1. Clone

```bash
git clone https://github.com/m-aboud/cv-inference-benchmark.git
cd cv-inference-benchmark
```

### 2. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
```

For GPU benchmarking:

```bash
pip install -r requirements-gpu.txt
```

### 3. Run CI-safe synthetic benchmark

```bash
python -m cvinferbench.cli benchmark \
  --config configs/synthetic_benchmark.yaml \
  --out runs/synthetic
```

### 4. Generate report

```bash
python -m cvinferbench.cli report \
  --results runs/synthetic/results.jsonl \
  --out runs/synthetic
```

Outputs:

```text
runs/synthetic/
├── results.jsonl
├── summary.csv
├── summary.md
├── map_vs_latency.png
└── system.json
```

---

## Example report

| backend | precision | batch | throughput img/s | p95 latency ms | mAP |
|---|---:|---:|---:|---:|---:|
| synthetic | fp32 | 1 | 580.2 | 2.41 | 0.482 |
| synthetic | fp16 | 4 | 1810.6 | 5.92 | 0.477 |
| synthetic | int8 | 8 | 2955.9 | 7.81 | 0.461 |

The generated plot highlights the practical trade-off between speed and accuracy.

---

## Benchmark configuration

```yaml
run:
  name: yolov8_gpu_selection
  seed: 42
  warmup_iterations: 20
  benchmark_iterations: 100
  device: cuda:0

dataset:
  type: image_folder
  path: data/images
  annotation_path: data/annotations/instances_val.json
  image_size: [640, 640]
  limit: 500

models:
  - name: yolov8n_pytorch
    backend: pytorch
    task: detection
    model_path: models/yolov8n.torchscript.pt
    precision: fp16
    batch_sizes: [1, 4, 8, 16]

  - name: yolov8n_tensorrt_int8
    backend: tensorrt
    task: detection
    model_path: models/yolov8n_int8.engine
    precision: int8
    batch_sizes: [1, 4, 8, 16]

report:
  latency_percentiles: [50, 90, 95, 99]
  primary_latency_percentile: 95
```

---

## Supported workflows

### PyTorch benchmark

```bash
python -m cvinferbench.cli benchmark \
  --config configs/pytorch_fp16.yaml \
  --out runs/pytorch-fp16
```

### TensorFlow benchmark

```bash
python -m cvinferbench.cli benchmark \
  --config configs/tensorflow_fp16.yaml \
  --out runs/tensorflow-fp16
```

### TensorRT build helper

```bash
python -m cvinferbench.quantization.trt_builder \
  --onnx models/yolov8n.onnx \
  --engine models/yolov8n_fp16.engine \
  --fp16 \
  --workspace-gb 8
```

### INT8 calibration skeleton

```bash
python -m cvinferbench.quantization.trt_builder \
  --onnx models/yolov8n.onnx \
  --engine models/yolov8n_int8.engine \
  --int8 \
  --calibration-cache calibration/yolov8n.cache \
  --workspace-gb 8
```

---

## Methodology summary

1. **Warm up first** to stabilize GPU clocks, kernels, memory allocation, and graph-level optimizations.
2. **Synchronize timing boundaries** for CUDA backends so latency is measured around actual GPU execution.
3. **Report percentiles**, not only averages, because tail latency matters in production video and robotics pipelines.
4. **Track accuracy alongside latency** because FP16/INT8 optimization can change model outputs.
5. **Record system metadata** including GPU, driver, CUDA, Python, and package versions.
6. **Use the same preprocessing** across backends to avoid unfair comparisons.

More detail: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)

---

## GPU profiling with Nsight Systems

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --output=runs/nsight/yolov8n_trt \
  python -m cvinferbench.cli benchmark \
    --config configs/tensorrt_fp16.yaml \
    --out runs/tensorrt-fp16
```

The benchmark runner emits NVTX ranges when `nvtx` is installed, making it easier to inspect preprocessing, inference, and postprocessing boundaries.

---

## Example use cases

- Selecting a YOLO/SSD/Faster R-CNN model for edge deployment
- Comparing TensorRT FP16 vs. INT8 before production rollout
- Validating whether batch size improves throughput without unacceptable p95 latency
- Building an AI infrastructure portfolio project around CUDA and inference operations
- Creating reproducible model-selection reports for stakeholders

---

## Roadmap

- [ ] Native ONNX Runtime backend
- [ ] Triton Inference Server benchmark mode
- [ ] Prometheus exporter for continuous benchmark labs
- [ ] Automated COCO val2017 downloader
- [ ] Power draw and energy-per-inference tracking
- [ ] GitHub Pages benchmark report publishing

---

## Resume bullet

> Built a computer-vision inference benchmarking suite comparing PyTorch, TensorFlow, and TensorRT backends across FP32/FP16/INT8 precision modes on CUDA GPUs, producing structured throughput, latency percentile, and mAP-vs-latency reports for model selection and production deployment decisions.

---

## License

MIT License. See [`LICENSE`](LICENSE).
