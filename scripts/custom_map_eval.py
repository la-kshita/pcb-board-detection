"""Compute mAP at an arbitrary IoU matching threshold, e.g. DeepPCB's own IoU>0.33 convention.

DeepPCB's published 98.6% mAP uses IoU > 0.33 as the true-positive criterion, not the
standard IoU >= 0.5 (see docs/datasets.md). Ultralytics' built-in val() only reports
mAP at the standard COCO thresholds (0.5, and 0.5:0.95 in steps of 0.05), so this script
reproduces DeepPCB's own convention from raw predictions, for an apples-to-apples
comparison with the numbers reported in the literature.

Method: greedy per-image IoU matching, then AP per class as the area under the
precision-recall curve (all-point interpolation, as in Pascal VOC 2010+). Recall is
measured against every ground-truth box, so defects that were never detected lower the
score. Small differences from Ultralytics or pycocotools (101-point interpolation) are
expected.

Usage (after ultralytics predict() has written YOLO-format label+confidence files,
i.e. predict(..., save_txt=True, save_conf=True)):

    from scripts.custom_map_eval import compute_map_at_iou
    result = compute_map_at_iou(pred_dir, gt_dir, image_size=(640, 640),
                                 num_classes=6, iou_threshold=0.33)
    print(result["mAP"], result["per_class"])
"""

from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou


def _load_yolo_boxes(txt_path: Path, img_w: int, img_h: int, has_conf: bool = False):
    """Parse one YOLO-format label file: 'cls cx cy w h' or 'cls cx cy w h conf'."""
    if not txt_path.exists():
        empty_boxes = torch.zeros((0, 4))
        empty_classes = torch.zeros((0,), dtype=torch.long)
        return (empty_boxes, empty_classes, torch.zeros((0,))) if has_conf else (empty_boxes, empty_classes)

    boxes, classes, confs = [], [], []
    for line in txt_path.read_text().splitlines():
        parts = [float(x) for x in line.split()]
        cls, cx, cy, w, h = parts[:5]
        x1, y1 = (cx - w / 2) * img_w, (cy - h / 2) * img_h
        x2, y2 = (cx + w / 2) * img_w, (cy + h / 2) * img_h
        boxes.append([x1, y1, x2, y2])
        classes.append(int(cls))
        if has_conf:
            confs.append(parts[5])

    boxes_t = torch.tensor(boxes) if boxes else torch.zeros((0, 4))
    classes_t = torch.tensor(classes, dtype=torch.long) if classes else torch.zeros((0,), dtype=torch.long)
    if has_conf:
        return boxes_t, classes_t, torch.tensor(confs) if confs else torch.zeros((0,))
    return boxes_t, classes_t


def average_precision(scores, tps, n_gt: int) -> float:
    """Area under the precision-recall curve, with recall = TP / all ground-truth boxes."""
    if n_gt == 0:
        raise ValueError("AP is undefined for a class with no ground-truth boxes")
    if len(scores) == 0:
        return 0.0

    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    tp_cum = np.cumsum(np.asarray(tps, dtype=float)[order])

    # Detections with equal confidence share one point on the curve, so their order can't matter.
    sorted_scores = scores[order]
    last_of_tie = np.append(sorted_scores[1:] != sorted_scores[:-1], True)
    recall = tp_cum[last_of_tie] / n_gt
    precision = tp_cum[last_of_tie] / (np.flatnonzero(last_of_tie) + 1)

    # At each recall level, use the best precision available at that recall or higher.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def compute_map_at_iou(pred_dir: Path, gt_dir: Path, image_size: tuple, num_classes: int, iou_threshold: float):
    img_w, img_h = image_size
    scores_by_class = {c: [] for c in range(num_classes)}
    tp_by_class = {c: [] for c in range(num_classes)}
    n_gt_by_class = {c: 0 for c in range(num_classes)}

    for gt_file in sorted(Path(gt_dir).glob("*.txt")):
        gt_boxes, gt_classes = _load_yolo_boxes(gt_file, img_w, img_h)
        for c in gt_classes.tolist():
            n_gt_by_class[c] += 1
        matched = torch.zeros(len(gt_boxes), dtype=torch.bool)

        pred_file = Path(pred_dir) / gt_file.name
        pred_boxes, pred_classes, pred_confs = _load_yolo_boxes(pred_file, img_w, img_h, has_conf=True)
        order = torch.argsort(pred_confs, descending=True)

        for i in order.tolist():
            cls = int(pred_classes[i])
            scores_by_class.setdefault(cls, [])
            tp_by_class.setdefault(cls, [])
            scores_by_class[cls].append(float(pred_confs[i]))

            same_class_mask = gt_classes == cls
            if same_class_mask.any():
                ious = box_iou(pred_boxes[i : i + 1], gt_boxes)[0]
                ious = ious * same_class_mask.float() * (~matched).float()
                best_iou, best_idx = ious.max(0)
                if best_iou > iou_threshold:
                    tp_by_class[cls].append(1)
                    matched[best_idx] = True
                    continue
            tp_by_class[cls].append(0)

    ap_per_class = {}
    for c in range(num_classes):
        if n_gt_by_class[c] == 0:
            continue
        ap_per_class[c] = average_precision(scores_by_class[c], tp_by_class[c], n_gt_by_class[c])

    mean_ap = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return {"mAP": mean_ap, "per_class": ap_per_class, "n_gt_by_class": n_gt_by_class}
