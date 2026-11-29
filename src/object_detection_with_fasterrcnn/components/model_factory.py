from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


@dataclass(frozen=True)
class _BackboneSpec:
    builder: Callable[..., FasterRCNN]
    weights: Any  # a torchvision weights enum member (COCO-pretrained)


# Registry: adding a backbone is one line here + its name in SUPPORTED_BACKBONES
BACKBONES: dict[str, _BackboneSpec] = {
    "resnet50_fpn": _BackboneSpec(fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.DEFAULT),
    "mobilenet_v3_large_fpn": _BackboneSpec(
        fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    ),
}


def build_model(backbone: str, num_classes: int, pretrained: bool, **model_kwargs: Any) -> FasterRCNN:
    """Faster R-CNN with a new classification head for `num_classes` (background included).

    pretrained=True: COCO weights (downloaded once into TORCH_HOME), then the head is replaced.
    pretrained=False: random init, nothing downloaded (for tests).
    model_kwargs go to the builder, e.g. min_size / max_size.
    """
    spec = BACKBONES.get(backbone)
    if spec is None:
        raise CustomException(f"Unknown backbone '{backbone}'. Supported: {sorted(BACKBONES)}")
    if num_classes < 2:
        raise CustomException(f"num_classes must be >= 2 (background + at least one class), got {num_classes}")

    try:
        if pretrained:
            model = spec.builder(weights=spec.weights, **model_kwargs)
        else:
            model = spec.builder(weights=None, weights_backbone=None, **model_kwargs)
    except (OSError, RuntimeError) as e:  # download failure or corrupt cached weights
        raise CustomException(
            f"Failed to build '{backbone}' (pretrained={pretrained}): {e}. Check the network and TORCH_HOME.", e
        ) from e

    # Transfer learning: keep everything COCO learned, swap only the final classifier.
    # The COCO head predicts 91 classes; ours predicts num_classes.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
