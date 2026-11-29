import albumentations as A

from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams

BBOX_FORMAT = "pascal_voc"  # albumentations' name for x1 y1 x2 y2 in pixels


def build_transforms(train: bool, aug: AugmentationParams) -> A.Compose:
    """Box-aware augmentation. Train: random ops. Eval: no ops (deterministic).

    Works on uint8 HxWx3 numpy images; tensor conversion happens afterwards
    with image_to_tensor, which inference shares.
    """
    ops = (
        [
            A.HorizontalFlip(p=aug.horizontal_flip_p),
            A.RandomBrightnessContrast(p=aug.brightness_contrast_p),
        ]
        if train
        else [A.NoOp()]
    )
    return A.Compose(
        ops,
        bbox_params=A.BboxParams(
            format=BBOX_FORMAT,
            label_fields=["labels"],  # keeps labels aligned when a box is dropped
            min_visibility=aug.min_visibility,
        ),
    )
