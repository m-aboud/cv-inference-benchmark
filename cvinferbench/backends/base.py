from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class Detection:
    image_id: int
    bbox_xyxy: tuple[float, float, float, float]
    score: float
    label: int


@dataclass(slots=True)
class InferenceOutput:
    detections: list[Detection]
    raw: Any | None = None


class ModelBackend(ABC):
    """Backend contract shared by all inference engines."""

    def __init__(self, name: str, model_path: str | None, precision: str, device: str = "auto") -> None:
        self.name = name
        self.model_path = model_path
        self.precision = precision
        self.device = device

    @abstractmethod
    def load(self) -> None:
        """Load the model and prepare execution resources."""

    @abstractmethod
    def infer(self, batch: np.ndarray, image_ids: list[int]) -> InferenceOutput:
        """Run inference on a batch of preprocessed images."""

    def synchronize(self) -> None:
        """Synchronize async backends before reading timing values."""
        return None

    def close(self) -> None:
        """Release backend-specific resources."""
        return None
