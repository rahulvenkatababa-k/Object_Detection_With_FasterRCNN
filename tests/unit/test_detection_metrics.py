import torch

from object_detection_with_fasterrcnn.utils.detection_metrics import match_detections, precision_recall_f1


def _t(boxes: list) -> torch.Tensor:
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def test_perfect_match() -> None:
    assert match_detections(_t([[0, 0, 10, 10]]), torch.tensor([0.9]), _t([[0, 0, 10, 10]]), 0.5) == (1, 0, 0)


def test_no_predictions_all_missed() -> None:
    assert match_detections(_t([]), torch.tensor([]), _t([[0, 0, 10, 10], [20, 20, 30, 30]]), 0.5) == (0, 0, 2)


def test_no_ground_truth_all_false() -> None:
    assert match_detections(_t([[0, 0, 10, 10]]), torch.tensor([0.9]), _t([]), 0.5) == (0, 1, 0)


def test_low_iou_is_miss_and_false_alarm() -> None:
    # overlap 5x10 / union 150 = 0.33 < 0.5
    assert match_detections(_t([[5, 0, 15, 10]]), torch.tensor([0.9]), _t([[0, 0, 10, 10]]), 0.5) == (0, 1, 1)


def test_duplicate_detection_counts_once() -> None:
    preds = _t([[0, 0, 10, 10], [1, 1, 10, 10]])
    assert match_detections(preds, torch.tensor([0.9, 0.8]), _t([[0, 0, 10, 10]]), 0.5) == (1, 1, 0)


def test_two_objects_two_predictions() -> None:
    gts = _t([[0, 0, 10, 10], [50, 50, 60, 60]])
    preds = _t([[50, 50, 60, 60], [0, 0, 10, 10]])  # listed in the other order
    assert match_detections(preds, torch.tensor([0.7, 0.9]), gts, 0.5) == (2, 0, 0)


def test_precision_recall_f1() -> None:
    result = precision_recall_f1(tp=8, fp=2, fn=2)
    assert result == {"precision": 0.8, "recall": 0.8, "f1": 0.8000000000000002} or abs(result["f1"] - 0.8) < 1e-9


def test_precision_recall_undefined_is_zero() -> None:
    assert precision_recall_f1(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
