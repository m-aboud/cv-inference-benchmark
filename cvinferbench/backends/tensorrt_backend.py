from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cvinferbench.backends.base import Detection, InferenceOutput, ModelBackend


class TensorRTBackend(ModelBackend):
    """TensorRT engine inference adapter using TensorRT 10-style tensor bindings.

    This implementation uses ``tensorrt`` plus ``cuda-python`` (`from cuda import cudart`).
    It assumes the engine has one image input and one detection-like output where the last
    dimension is at least six values: [x1, y1, x2, y2, score, class]. For other exporters,
    override ``_to_detections`` or add a postprocessor under ``metrics/``.
    """

    def load(self) -> None:
        try:
            import tensorrt as trt
            from cuda import cudart
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT backend requires tensorrt and cuda-python. "
                "An NVIDIA NGC container is the easiest starting point."
            ) from exc

        if not self.model_path:
            raise ValueError("TensorRT backend requires model_path pointing to a .engine file.")
        if not Path(self.model_path).exists():
            raise FileNotFoundError(self.model_path)

        self.trt = trt
        self.cudart = cudart
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(self.model_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Unable to deserialize TensorRT engine: {self.model_path}")
        self.context = self.engine.create_execution_context()
        err, self.stream = cudart.cudaStreamCreate()
        self._check_cuda(err, "cudaStreamCreate")
        self.input_name = self._find_first_tensor(mode=trt.TensorIOMode.INPUT)
        self.output_names = self._find_tensors(mode=trt.TensorIOMode.OUTPUT)

    def infer(self, batch: np.ndarray, image_ids: list[int]) -> InferenceOutput:
        trt = self.trt
        cudart = self.cudart
        batch = np.ascontiguousarray(batch.astype(np.float16 if self.precision == "fp16" else np.float32))

        if not self.context.set_input_shape(self.input_name, tuple(batch.shape)):
            raise RuntimeError(f"Failed to set TensorRT input shape for {self.input_name}: {batch.shape}")

        allocations: list[tuple[int, int]] = []
        output_arrays: dict[str, np.ndarray] = {}
        try:
            # Input allocation and host-to-device copy.
            input_bytes = batch.nbytes
            err, input_ptr = cudart.cudaMalloc(input_bytes)
            self._check_cuda(err, "cudaMalloc(input)")
            allocations.append((input_ptr, input_bytes))
            self.context.set_tensor_address(self.input_name, int(input_ptr))
            err = cudart.cudaMemcpyAsync(
                input_ptr,
                batch.ctypes.data,
                input_bytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream,
            )
            self._check_cuda(err, "cudaMemcpyAsync(H2D)")

            # Output allocations.
            for name in self.output_names:
                shape = tuple(int(dim) for dim in self.context.get_tensor_shape(name))
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                host = np.empty(shape, dtype=dtype)
                err, ptr = cudart.cudaMalloc(host.nbytes)
                self._check_cuda(err, f"cudaMalloc({name})")
                allocations.append((ptr, host.nbytes))
                self.context.set_tensor_address(name, int(ptr))
                output_arrays[name] = host

            if not self.context.execute_async_v3(stream_handle=self.stream):
                raise RuntimeError("TensorRT execute_async_v3 returned false")

            for name, host in output_arrays.items():
                ptr = self.context.get_tensor_address(name)
                err = cudart.cudaMemcpyAsync(
                    host.ctypes.data,
                    ptr,
                    host.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    self.stream,
                )
                self._check_cuda(err, f"cudaMemcpyAsync(D2H:{name})")

            self.synchronize()
            return InferenceOutput(
                detections=self._to_detections(list(output_arrays.values()), image_ids),
                raw=output_arrays,
            )
        finally:
            for ptr, _ in allocations:
                cudart.cudaFree(ptr)

    def synchronize(self) -> None:
        err = self.cudart.cudaStreamSynchronize(self.stream)
        self._check_cuda(err, "cudaStreamSynchronize")

    def close(self) -> None:
        if hasattr(self, "stream"):
            self.cudart.cudaStreamDestroy(self.stream)

    def _find_tensors(self, mode: Any) -> list[str]:
        names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == mode:
                names.append(name)
        return names

    def _find_first_tensor(self, mode: Any) -> str:
        names = self._find_tensors(mode)
        if not names:
            raise RuntimeError(f"No TensorRT tensor found for mode={mode}")
        return names[0]

    @staticmethod
    def _check_cuda(err: Any, operation: str) -> None:
        if isinstance(err, tuple):
            err = err[0]
        if int(err) != 0:
            raise RuntimeError(f"CUDA error during {operation}: {err}")

    def _to_detections(self, outputs: list[np.ndarray], image_ids: list[int]) -> list[Detection]:
        if not outputs:
            return []
        arr = np.asarray(outputs[0])
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim < 3 or arr.shape[-1] < 6:
            return []
        detections: list[Detection] = []
        for batch_idx, image_id in enumerate(image_ids):
            rows = arr[min(batch_idx, arr.shape[0] - 1)]
            for row in rows:
                if row.shape[0] < 6:
                    continue
                score = float(row[4])
                if score <= 0:
                    continue
                detections.append(
                    Detection(
                        image_id=image_id,
                        bbox_xyxy=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                        score=score,
                        label=int(row[5]),
                    )
                )
        return detections
