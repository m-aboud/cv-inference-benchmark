# Backend Notes

## Synthetic

Used for CI, smoke testing, and demonstrating the reporting flow without GPU dependencies. It is not a performance benchmark.

## PyTorch

The PyTorch adapter supports TorchScript models and `torch.amp.autocast` for FP16 inference. The generic postprocessor expects detection tensors shaped like `[x1, y1, x2, y2, score, class]`.

## TensorFlow

The TensorFlow adapter expects a SavedModel with a `serving_default` signature. It includes a mixed-precision policy switch for FP16 experiments.

## TensorRT

TensorRT engine execution requires version-specific CUDA memory binding. This repo includes:

- engine loading validation
- `trtexec` build helper
- a clean adapter extension point

For full production TensorRT execution, implement buffer allocation using your chosen CUDA Python binding and TensorRT version.
