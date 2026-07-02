from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cvinferbench.backends.base import Detection


def to_coco_results(predictions: list[Detection], output_path: str | Path) -> Path:
    """Write predictions in COCO result format.

    COCO expects bounding boxes as [x, y, width, height].
    """
    rows: list[dict[str, Any]] = []
    for pred in predictions:
        x1, y1, x2, y2 = pred.bbox_xyxy
        rows.append(
            {
                "image_id": pred.image_id,
                "category_id": pred.label,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": pred.score,
            }
        )
    path = Path(output_path)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def evaluate_coco(annotation_path: str | Path, result_path: str | Path, iou_type: str = "bbox") -> dict[str, float]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("COCO evaluation requires pycocotools. Install with: pip install -e '.[coco]'") from exc

    coco_gt = COCO(str(annotation_path))
    coco_dt = coco_gt.loadRes(str(result_path))
    evaluator = COCOeval(coco_gt, coco_dt, iou_type)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats.tolist()
    return {
        "map_50_95": float(stats[0]),
        "map_50": float(stats[1]),
        "map_75": float(stats[2]),
        "mar_1": float(stats[6]),
        "mar_10": float(stats[7]),
        "mar_100": float(stats[8]),
    }
