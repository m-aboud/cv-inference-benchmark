# Benchmarking Methodology

This project treats inference benchmarking as an engineering experiment, not a one-off stopwatch measurement.

## Measurement principles

### 1. Separate warmup from benchmark iterations

GPU inference has warmup effects from memory allocation, kernel selection, graph optimizations, CUDA context creation, and device clock behavior. Warmup iterations are excluded from final measurements.

### 2. Prefer latency distributions over averages

The suite reports p50, p90, p95, and p99 latency. Mean latency can hide tail behavior, while p95 and p99 better represent real-time video and interactive workloads.

### 3. Synchronize asynchronous GPU execution

CUDA operations are commonly asynchronous. A backend must synchronize before stopping the timer or use CUDA events correctly. The core runner provides a common timing boundary and each backend exposes a `synchronize()` hook.

### 4. Keep preprocessing consistent

All backends receive the same normalized NCHW input from the shared data loader unless a backend explicitly documents a different requirement. This avoids comparing model export differences instead of inference runtime.

### 5. Track accuracy and performance together

Precision changes such as FP16 or INT8 may improve latency and throughput, but they can also affect outputs. The final report includes mAP or an approximation so speed is never considered without quality.

### 6. Capture environment metadata

Benchmark artifacts include Python, package versions, platform metadata, and `nvidia-smi` GPU details when available. This makes results easier to reproduce and audit.

## Suggested experiment design

| Step | Action |
|---|---|
| 1 | Select one representative validation dataset. |
| 2 | Export the same model to TorchScript, SavedModel, ONNX, and TensorRT where applicable. |
| 3 | Run FP32 baseline first. |
| 4 | Run FP16 and INT8 variants using the same image resolution and preprocessing. |
| 5 | Compare p95 latency, throughput, GPU memory, and mAP. |
| 6 | Re-run the shortlist three times and average the final candidates. |
| 7 | Validate the selected model in the actual serving path before production. |

## Report interpretation

- **Lowest p95 latency** is usually the best fit for real-time single-stream use cases.
- **Highest throughput** is usually better for batch/offline workloads.
- **Best mAP** may be unacceptable if the model violates latency requirements.
- **INT8** should be accepted only if mAP degradation is within the product tolerance.

## Common pitfalls

- Measuring only the first inference call.
- Comparing different preprocessing pipelines.
- Forgetting CUDA synchronization.
- Reporting FPS without batch size and latency percentiles.
- Ignoring data transfer time when deployment includes host-device copies.
- Treating synthetic benchmark results as production evidence.
