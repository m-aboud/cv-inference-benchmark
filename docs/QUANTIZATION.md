# Quantization Workflow

## FP16

FP16 is usually the first optimization to test on NVIDIA GPUs because it often improves throughput and latency with low engineering overhead.

```bash
python -m cvinferbench.quantization.trt_builder \
  --onnx models/detector.onnx \
  --engine models/detector_fp16.engine \
  --fp16
```

## INT8

INT8 requires calibration data representative of production inputs.

```bash
python -m cvinferbench.quantization.trt_builder \
  --onnx models/detector.onnx \
  --engine models/detector_int8.engine \
  --int8 \
  --fp16 \
  --calibration-cache calibration/detector.cache
```

## Acceptance criteria

A practical production gate:

- p95 latency improves enough to justify deployment complexity.
- mAP degradation remains within business tolerance.
- Edge cases are manually inspected.
- The model is validated on the target GPU and driver stack.
