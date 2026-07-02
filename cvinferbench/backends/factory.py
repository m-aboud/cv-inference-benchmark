from __future__ import annotations

from cvinferbench.backends.base import ModelBackend
from cvinferbench.backends.pytorch_backend import PyTorchBackend
from cvinferbench.backends.synthetic_backend import SyntheticBackend
from cvinferbench.backends.tensorflow_backend import TensorFlowBackend
from cvinferbench.backends.tensorrt_backend import TensorRTBackend
from cvinferbench.core.config import ModelConfig


def create_backend(model: ModelConfig, device: str) -> ModelBackend:
    mapping = {
        "synthetic": SyntheticBackend,
        "pytorch": PyTorchBackend,
        "tensorflow": TensorFlowBackend,
        "tensorrt": TensorRTBackend,
    }
    cls = mapping[model.backend]
    return cls(name=model.name, model_path=model.model_path, precision=model.precision, device=device)
