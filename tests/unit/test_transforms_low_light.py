import numpy as np

from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams
from object_detection_with_fasterrcnn.utils.transforms import build_transforms


def _aug(**overrides) -> AugmentationParams:
    base = dict(horizontal_flip_p=0.0, brightness_contrast_p=0.0, min_visibility=0.3)
    return AugmentationParams(**{**base, **overrides})


def _run(aug: AugmentationParams, train: bool = True):
    image = np.full((60, 80, 3), 200, dtype=np.uint8)
    return build_transforms(train, aug)(image=image, bboxes=[[10, 10, 40, 40]], labels=[1])


def test_low_light_darkens_within_the_configured_range():
    aug = _aug(low_light_p=1.0, low_light_brightness_min=0.25, low_light_brightness_max=0.5, low_light_blur_p=0.0)
    for _ in range(20):
        out = _run(aug)
        assert 200 * 0.25 - 1 <= out["image"].mean() <= 200 * 0.5 + 1


def test_low_light_never_moves_boxes_or_labels():
    aug = _aug(low_light_p=1.0, low_light_brightness_min=0.25, low_light_brightness_max=0.8, low_light_blur_p=1.0)
    out = _run(aug)
    assert np.allclose(out["bboxes"], [[10, 10, 40, 40]])
    assert list(out["labels"]) == [1]


def test_low_light_is_off_by_default():
    out = _run(_aug())
    assert out["image"].mean() == 200


def test_eval_transforms_ignore_low_light_settings():
    aug = _aug(low_light_p=1.0, low_light_brightness_min=0.25, low_light_brightness_max=0.5)
    out = _run(aug, train=False)
    assert out["image"].mean() == 200
