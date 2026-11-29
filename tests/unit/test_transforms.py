import numpy as np

from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams
from object_detection_with_fasterrcnn.utils.transforms import build_transforms

ALWAYS_FLIP = AugmentationParams(horizontal_flip_p=1.0, brightness_contrast_p=0.0, min_visibility=0.0)


def _image(height: int = 100, width: int = 200) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_flip_moves_boxes() -> None:
    out = build_transforms(train=True, aug=ALWAYS_FLIP)(image=_image(), bboxes=[[10, 20, 50, 60]], labels=[1])

    np.testing.assert_allclose(np.asarray(out["bboxes"])[0], [150, 20, 190, 60])  # x' = W - x
    assert list(out["labels"]) == [1]


def test_flip_mirrors_pixels() -> None:
    image = _image()
    out = build_transforms(train=True, aug=ALWAYS_FLIP)(image=image, bboxes=[], labels=[])

    np.testing.assert_array_equal(out["image"], image[:, ::-1])


def test_eval_has_no_randomness() -> None:
    image = _image()
    transforms = build_transforms(train=False, aug=ALWAYS_FLIP)  # aug ignored in eval mode

    for _ in range(3):
        out = transforms(image=image, bboxes=[[10, 20, 50, 60]], labels=[1])
        np.testing.assert_array_equal(out["image"], image)
        np.testing.assert_allclose(np.asarray(out["bboxes"])[0], [10, 20, 50, 60])


def test_empty_boxes_supported() -> None:
    out = build_transforms(train=True, aug=ALWAYS_FLIP)(image=_image(), bboxes=[], labels=[])
    assert len(out["bboxes"]) == 0
