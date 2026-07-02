from __future__ import annotations

from pathlib import Path

import numpy as np

from cvinferbench.data.images import iter_image_folder_batches


def export_calibration_npy(
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    image_size: tuple[int, int] = (640, 640),
    limit: int = 512,
    batch_size: int = 8,
) -> list[Path]:
    """Export preprocessed calibration batches as .npy files for custom INT8 calibrators."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, batch in enumerate(
        iter_image_folder_batches(path=str(image_dir), image_size=image_size, limit=limit, batch_size=batch_size)
    ):
        path = out / f"calibration_batch_{idx:04d}.npy"
        np.save(path, batch.images)
        paths.append(path)
    return paths
