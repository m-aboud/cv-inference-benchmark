from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cvinferbench.backends.base import Detection, InferenceOutput, ModelBackend


class PyTorchBackend(ModelBackend):
    """PyTorch/TorchScript inference adapter.

    The adapter intentionally keeps postprocessing generic. For real models, provide a model
    that returns either Nx6 tensors [x1, y1, x2, y2, score, class] per image or customize
    ``_to_detections`` for the target architecture.
    """

    def load(self) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch backend requires torch. Install the GPU extras.") from exc

        if not self.model_path:
            raise ValueError("PyTorch backend requires model_path.")

        self.torch = torch
        self.device_obj = torch.device("cuda:0" if self.device == "auto" and torch.cuda.is_available() else self.device)
        path = Path(self.model_path)
        self.model: Any = torch.jit.load(path, map_location=self.device_obj)
        self.model.eval()
        if self.precision == "fp16":
            self.model.half()

    def infer(self, batch: np.ndarray, image_ids: list[int]) -> InferenceOutput:
        torch = self.torch
        tensor = torch.from_numpy(batch).to(self.device_obj, non_blocking=True)
        tensor = tensor.half() if self.precision == "fp16" else tensor.float()

        with torch.no_grad():
            if self.precision == "fp16" and self.device_obj.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    output = self.model(tensor)
            else:
                output = self.model(tensor)
        return InferenceOutput(detections=self._to_detections(output, image_ids), raw=None)

    def synchronize(self) -> None:
        if self.device_obj.type == "cuda":
            self.torch.cuda.synchronize(self.device_obj)

    def _to_detections(self, output: Any, image_ids: list[int]) -> list[Detection]:
        torch = self.torch
        if isinstance(output, torch.Tensor):
            output = [output]
        if isinstance(output, tuple):
            output = output[0]
        detections: list[Detection] = []
        for idx, pred in enumerate(output):
            if hasattr(pred, "detach"):
                pred = pred.detach().float().cpu().numpy()
            arr = np.asarray(pred)
            if arr.ndim == 1:
                arr = arr[None, :]
            for row in arr:
                if row.shape[0] < 6:
                    continue
                detections.append(
                    Detection(
                        image_id=image_ids[min(idx, len(image_ids) - 1)],
                        bbox_xyxy=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                        score=float(row[4]),
                        label=int(row[5]),
                    )
                )
        return detections
