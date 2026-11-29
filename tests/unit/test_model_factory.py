import pytest
import torch

from object_detection_with_fasterrcnn.components.model_factory import BACKBONES, build_model
from object_detection_with_fasterrcnn.constants import NUM_CLASSES, SUPPORTED_BACKBONES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


def test_registry_matches_constants() -> None:
    # the config manager validates against SUPPORTED_BACKBONES; the factory must build exactly those
    assert set(BACKBONES) == set(SUPPORTED_BACKBONES)


@pytest.mark.parametrize("backbone", SUPPORTED_BACKBONES)
def test_head_replaced_for_our_classes(backbone: str) -> None:
    model = build_model(backbone, num_classes=NUM_CLASSES, pretrained=False)

    predictor = model.roi_heads.box_predictor
    assert predictor.cls_score.out_features == NUM_CLASSES  # 2: background + gun
    assert predictor.bbox_pred.out_features == NUM_CLASSES * 4  # 4 box values per class


def test_unknown_backbone_raises() -> None:
    with pytest.raises(CustomException, match="Unknown backbone 'resnet18'"):
        build_model("resnet18", num_classes=NUM_CLASSES, pretrained=False)


def test_too_few_classes_raises() -> None:
    with pytest.raises(CustomException, match="num_classes must be >= 2"):
        build_model("mobilenet_v3_large_fpn", num_classes=1, pretrained=False)


@pytest.mark.slow
def test_eval_mode_returns_predictions() -> None:
    model = build_model("mobilenet_v3_large_fpn", num_classes=NUM_CLASSES, pretrained=False, min_size=128, max_size=256)
    model.eval()

    with torch.no_grad():
        predictions = model([torch.rand(3, 100, 120)])

    assert len(predictions) == 1
    assert set(predictions[0]) == {"boxes", "labels", "scores"}
