from __future__ import annotations

from cvinferbench.backends.base import Detection
from cvinferbench.metrics.detection import approximate_map, iou_xyxy


def test_iou_xyxy_perfect_overlap() -> None:
    box = (0.0, 0.0, 10.0, 10.0)
    assert iou_xyxy(box, box) == 1.0


def test_approximate_map_range() -> None:
    refs = {0: [{"bbox_xyxy": (0.0, 0.0, 10.0, 10.0), "label": 1}]}
    preds = [Detection(image_id=0, bbox_xyxy=(0.0, 0.0, 10.0, 10.0), score=0.9, label=1)]
    value = approximate_map(preds, refs)
    assert 0.0 <= value <= 1.0
