import albumentations as A

from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams

BBOX_FORMAT = "pascal_voc"  # albumentations' name for x1 y1 x2 y2 in pixels
LOW_LIGHT_BLUR_SIGMA = (0.5, 2.5)


def _low_light(aug: AugmentationParams) -> A.Sequential:
    """Night-camera conditions as a RANGE: one random darkening factor for the whole image,
    sometimes with blur. Evaluation uses one fixed point (x0.35, sigma 2) inside this range,
    so the model can't simply memorise the test transform.
    """
    return A.Sequential(
        [
            A.MultiplicativeNoise(
                multiplier=(aug.low_light_brightness_min, aug.low_light_brightness_max),
                per_channel=False,  # same factor for R, G, B: darker, not a colour shift
                elementwise=False,  # same factor for every pixel: darker, not noisy
                p=1.0,
            ),
            A.GaussianBlur(sigma_limit=LOW_LIGHT_BLUR_SIGMA, p=aug.low_light_blur_p),
        ],
        p=aug.low_light_p,
    )


def build_transforms(train: bool, aug: AugmentationParams) -> A.Compose:
    """Box-aware augmentation. Train: random ops. Eval: no ops (deterministic).

    Works on uint8 HxWx3 numpy images; tensor conversion happens afterwards
    with image_to_tensor, which inference shares.
    """
    ops = (
        [
            A.HorizontalFlip(p=aug.horizontal_flip_p),
            A.RandomBrightnessContrast(p=aug.brightness_contrast_p),
            _low_light(aug),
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
