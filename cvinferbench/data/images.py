from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cvinferbench.core.config import DatasetConfig


@dataclass(slots=True)
class Batch:
    image_ids: list[int]
    images: np.ndarray
    references: dict[int, list[dict[str, float | int]]]


def _preprocess_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size[::-1], interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    return np.transpose(image, (2, 0, 1))


def _synthetic_references(image_id: int, image_size: tuple[int, int]) -> list[dict[str, float | int]]:
    h, w = image_size
    # Deterministic pseudo-ground-truth used to exercise the reporting path.
    return [
        {"bbox_xyxy": (0.08 * w, 0.08 * h, 0.48 * w, 0.48 * h), "label": 1},
        {"bbox_xyxy": (0.40 * w, 0.35 * h, 0.82 * w, 0.86 * h), "label": 2},
    ]


def iter_synthetic_batches(
    *, image_size: tuple[int, int], limit: int, batch_size: int, seed: int
) -> Iterator[Batch]:
    rng = np.random.default_rng(seed)
    height, width = image_size
    for start in range(0, limit, batch_size):
        current_batch = min(batch_size, limit - start)
        images = rng.random((current_batch, 3, height, width), dtype=np.float32)
        image_ids = list(range(start, start + current_batch))
        refs = {image_id: _synthetic_references(image_id, image_size) for image_id in image_ids}
        yield Batch(image_ids=image_ids, images=images, references=refs)


def iter_image_folder_batches(
    *, path: str, image_size: tuple[int, int], limit: int, batch_size: int
) -> Iterator[Batch]:
    image_paths = sorted(
        p for p in Path(path).glob("**/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )[:limit]
    if not image_paths:
        raise FileNotFoundError(f"No images found under: {path}")

    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start : start + batch_size]
        images = np.stack([_preprocess_image(p, image_size) for p in chunk], axis=0)
        image_ids = list(range(start, start + len(chunk)))
        refs = {image_id: [] for image_id in image_ids}
        yield Batch(image_ids=image_ids, images=images, references=refs)


def iter_batches(config: DatasetConfig, *, batch_size: int, seed: int) -> Iterator[Batch]:
    if config.type == "synthetic":
        yield from iter_synthetic_batches(
            image_size=config.image_size,
            limit=config.limit,
            batch_size=batch_size,
            seed=seed,
        )
    elif config.type == "image_folder":
        if not config.path:
            raise ValueError("image_folder dataset requires dataset.path")
        yield from iter_image_folder_batches(
            path=config.path,
            image_size=config.image_size,
            limit=config.limit,
            batch_size=batch_size,
        )
    else:
        raise ValueError(f"Unsupported dataset type: {config.type}")
