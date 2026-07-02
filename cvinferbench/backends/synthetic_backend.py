from __future__ import annotations

import time

import numpy as np

from cvinferbench.backends.base import Detection, InferenceOutput, ModelBackend


class SyntheticBackend(ModelBackend):
    """CI-safe backend that mimics latency/accuracy trade-offs without GPU dependencies."""

    _latency_scale = {"fp32": 1.0, "fp16": 0.62, "int8": 0.42}
    _accuracy_penalty = {"fp32": 0.00, "fp16": 0.01, "int8": 0.035}

    def load(self) -> None:
        self._rng = np.random.default_rng(abs(hash((self.name, self.precision))) % (2**32))

    def infer(self, batch: np.ndarray, image_ids: list[int]) -> InferenceOutput:
        batch_size = batch.shape[0]
        base_ms = 0.0025 * batch_size * self._latency_scale.get(self.precision, 1.0)
        jitter = float(self._rng.normal(0.0, 0.0002))
        time.sleep(max(0.0001, base_ms + jitter))

        h, w = batch.shape[-2], batch.shape[-1]
        detections: list[Detection] = []
        penalty = self._accuracy_penalty.get(self.precision, 0.0)
        template_boxes = [
            (0.08 * w, 0.08 * h, 0.48 * w, 0.48 * h, 1),
            (0.40 * w, 0.35 * h, 0.82 * w, 0.86 * h, 2),
        ]
        noise_px = {"fp32": 8.0, "fp16": 12.0, "int8": 22.0}.get(self.precision, 10.0)
        for image_id in image_ids:
            for x1, y1, x2, y2, label in template_boxes:
                jitter = self._rng.normal(0.0, noise_px, size=4)
                box = (
                    float(np.clip(x1 + jitter[0], 0, w - 1)),
                    float(np.clip(y1 + jitter[1], 0, h - 1)),
                    float(np.clip(x2 + jitter[2], 1, w - 1)),
                    float(np.clip(y2 + jitter[3], 1, h - 1)),
                )
                score = float(np.clip(self._rng.uniform(0.78, 0.96) - penalty, 0.01, 0.99))
                detections.append(Detection(image_id=image_id, bbox_xyxy=box, score=score, label=label))
            # Add a low-confidence false positive to make precision realistic.
            if self._rng.random() < 0.25:
                detections.append(
                    Detection(
                        image_id=image_id,
                        bbox_xyxy=(0.55 * w, 0.10 * h, 0.72 * w, 0.28 * h),
                        score=float(self._rng.uniform(0.15, 0.40)),
                        label=3,
                    )
                )
        return InferenceOutput(detections=detections, raw=None)
