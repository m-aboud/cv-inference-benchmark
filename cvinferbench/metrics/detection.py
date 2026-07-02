from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

import numpy as np

from cvinferbench.backends.base import Detection


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union else 0.0


def approximate_map(
    predictions: list[Detection],
    references: dict[int, list[dict[str, float | int]]],
    *,
    iou_thresholds: list[float] | None = None,
) -> float:
    """Small dependency-free AP approximation for smoke tests and synthetic runs.

    For COCO-quality evaluation use ``metrics/coco.py`` with pycocotools.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.50, 0.75]
    if not references:
        return float("nan")

    preds_by_image: dict[int, list[Detection]] = defaultdict(list)
    for pred in sorted(predictions, key=lambda p: p.score, reverse=True):
        preds_by_image[pred.image_id].append(pred)

    aps: list[float] = []
    for threshold in iou_thresholds:
        tp = 0
        fp = 0
        total_gt = sum(len(items) for items in references.values())
        matched: dict[tuple[int, int], bool] = {}
        for image_id, preds in preds_by_image.items():
            gt_items = references.get(image_id, [])
            for pred in preds:
                best_iou = 0.0
                best_idx = -1
                for idx, gt in enumerate(gt_items):
                    if matched.get((image_id, idx)):
                        continue
                    if int(gt["label"]) != pred.label:
                        continue
                    score = iou_xyxy(pred.bbox_xyxy, gt["bbox_xyxy"])  # type: ignore[arg-type]
                    if score > best_iou:
                        best_iou = score
                        best_idx = idx
                if best_iou >= threshold and best_idx >= 0:
                    tp += 1
                    matched[(image_id, best_idx)] = True
                else:
                    fp += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / max(total_gt, 1)
        aps.append(float(precision * recall))
    return float(np.mean(aps)) if aps else float("nan")


def detections_to_dicts(predictions: list[Detection]) -> list[dict[str, object]]:
    return [asdict(item) for item in predictions]
