from __future__ import annotations

from typing import Any

import numpy as np

from cvinferbench.backends.base import Detection, InferenceOutput, ModelBackend


class TensorFlowBackend(ModelBackend):
    """TensorFlow SavedModel inference adapter."""

    def load(self) -> None:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow backend requires tensorflow. Install the GPU extras.") from exc

        if not self.model_path:
            raise ValueError("TensorFlow backend requires model_path pointing to a SavedModel.")

        self.tf = tf
        if self.precision == "fp16":
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        self.model = tf.saved_model.load(self.model_path)
        self.fn = self.model.signatures.get("serving_default")
        if self.fn is None:
            raise ValueError("SavedModel does not expose a serving_default signature.")

    def infer(self, batch: np.ndarray, image_ids: list[int]) -> InferenceOutput:
        tf = self.tf
        tensor = tf.convert_to_tensor(np.transpose(batch, (0, 2, 3, 1)))
        if self.precision == "fp16":
            tensor = tf.cast(tensor, tf.float16)
        outputs = self.fn(tensor)
        return InferenceOutput(detections=self._to_detections(outputs, image_ids), raw=None)

    def _to_detections(self, outputs: dict[str, Any], image_ids: list[int]) -> list[Detection]:
        # Common object-detection SavedModels expose boxes/classes/scores. Names vary by exporter.
        keys = {k.lower(): k for k in outputs}
        box_key = next((keys[k] for k in keys if "box" in k), None)
        score_key = next((keys[k] for k in keys if "score" in k), None)
        class_key = next((keys[k] for k in keys if "class" in k), None)
        if not (box_key and score_key and class_key):
            return []

        boxes = outputs[box_key].numpy()
        scores = outputs[score_key].numpy()
        classes = outputs[class_key].numpy()
        detections: list[Detection] = []
        for i, image_id in enumerate(image_ids):
            for box, score, label in zip(boxes[i], scores[i], classes[i], strict=False):
                y1, x1, y2, x2 = [float(v) for v in box]
                detections.append(
                    Detection(
                        image_id=image_id,
                        bbox_xyxy=(x1, y1, x2, y2),
                        score=float(score),
                        label=int(label),
                    )
                )
        return detections
