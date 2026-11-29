import torch
from torchvision.ops import box_iou


def match_detections(
    pred_boxes: torch.Tensor, pred_scores: torch.Tensor, gt_boxes: torch.Tensor, iou_threshold: float
) -> tuple[int, int, int]:
    """Greedy one-to-one matching for a single image. Returns (tp, fp, fn).

    Predictions are taken highest score first; each claims the unmatched ground-truth box
    with the highest IoU, if that IoU >= iou_threshold. Each ground-truth box can be matched once,
    so a duplicate detection of the same gun counts as a false positive.
    Single-class model: labels are not compared.
    """
    num_pred, num_gt = len(pred_boxes), len(gt_boxes)
    if num_pred == 0:
        return 0, 0, num_gt
    if num_gt == 0:
        return 0, num_pred, 0

    ious = box_iou(pred_boxes, gt_boxes)  # [num_pred, num_gt]
    matched = torch.zeros(num_gt, dtype=torch.bool)
    tp = 0
    for pred_index in torch.argsort(pred_scores, descending=True).tolist():
        candidates = ious[pred_index].clone()
        candidates[matched] = -1.0  # already claimed by a higher-scoring prediction
        best_iou, best_gt = candidates.max(dim=0)
        if best_iou.item() >= iou_threshold:
            matched[best_gt] = True
            tp += 1

    return tp, num_pred - tp, num_gt - tp


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """0.0 when a ratio is undefined (e.g. no predictions), so the JSON stays valid (no NaN)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
