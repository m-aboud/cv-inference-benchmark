from __future__ import annotations

from cvinferbench.core.config import load_config


def test_load_synthetic_config() -> None:
    config = load_config("configs/synthetic_benchmark.yaml")
    assert config.run.name == "synthetic_cv_backend_comparison"
    assert config.dataset.image_size == (640, 640)
    assert len(config.models) == 3
