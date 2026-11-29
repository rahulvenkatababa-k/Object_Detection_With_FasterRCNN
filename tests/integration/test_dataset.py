import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from object_detection_with_fasterrcnn.components.dataset import GunDetectionDataset, detection_collate
from object_detection_with_fasterrcnn.constants import NUM_CLASSES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.entity.config_entity import AugmentationParams
from object_detection_with_fasterrcnn.utils.transforms import build_transforms

ALWAYS_FLIP = AugmentationParams(horizontal_flip_p=1.0, brightness_contrast_p=0.0, min_visibility=0.0)


def _make_split(tmp_path: Path, specs: list[tuple[str, tuple[int, int], list, tuple]]) -> tuple[Path, Path]:
    """specs: (stem, (width, height), boxes, rgb_color). PNG keeps colours exact (JPEG would not)."""
    data_root = tmp_path / "raw_data"
    (data_root / "Images").mkdir(parents=True)
    samples = []
    for stem, size, boxes, color in specs:
        Image.new("RGB", size, color).save(data_root / "Images" / f"{stem}.png")
        samples.append(
            {
                "stem": stem,
                "image": f"Images/{stem}.png",
                "label": f"Labels/{stem}.txt",
                "width": size[0],
                "height": size[1],
                "boxes": boxes,
            }
        )
    split_file = tmp_path / "train.json"
    split_file.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return split_file, data_root


RED = (255, 0, 0)


def test_item_shapes_and_types(tmp_path: Path) -> None:
    split_file, root = _make_split(tmp_path, [("a", (200, 100), [[10, 20, 50, 60]], RED)])

    image, target = GunDetectionDataset(split_file, root)[0]

    assert image.shape == (3, 100, 200) and image.dtype == torch.float32
    assert target["boxes"].dtype == torch.float32
    assert torch.equal(target["boxes"], torch.tensor([[10.0, 20.0, 50.0, 60.0]]))
    assert target["labels"].dtype == torch.int64 and target["labels"].tolist() == [1]
    assert target["image_id"].item() == 0


def test_channels_are_rgb(tmp_path: Path) -> None:
    split_file, root = _make_split(tmp_path, [("a", (20, 10), [], RED)])

    image, _ = GunDetectionDataset(split_file, root)[0]

    assert image[0].min().item() == 1.0  # red channel full
    assert image[1:].max().item() == 0.0  # green and blue empty (would be swapped if BGR)


def test_negative_sample_shapes(tmp_path: Path) -> None:
    split_file, root = _make_split(tmp_path, [("a", (200, 100), [], RED)])

    _, target = GunDetectionDataset(split_file, root)[0]

    assert target["boxes"].shape == (0, 4)
    assert target["labels"].shape == (0,)


def test_transforms_applied_to_boxes(tmp_path: Path) -> None:
    split_file, root = _make_split(tmp_path, [("a", (200, 100), [[10, 20, 50, 60]], RED)])
    dataset = GunDetectionDataset(split_file, root, transforms=build_transforms(train=True, aug=ALWAYS_FLIP))

    _, target = dataset[0]

    assert torch.allclose(target["boxes"], torch.tensor([[150.0, 20.0, 190.0, 60.0]]))


def test_missing_image_raises(tmp_path: Path) -> None:
    split_file, root = _make_split(tmp_path, [("a", (20, 10), [], RED)])
    (root / "Images" / "a.png").unlink()

    with pytest.raises(CustomException, match="Could not read image"):
        GunDetectionDataset(split_file, root)[0]


def test_missing_split_file(tmp_path: Path) -> None:
    with pytest.raises(CustomException, match="Run the data split stage first"):
        GunDetectionDataset(tmp_path / "nope.json", tmp_path)


def test_empty_split_file(tmp_path: Path) -> None:
    split_file = tmp_path / "train.json"
    split_file.write_text(json.dumps({"samples": []}), encoding="utf-8")

    with pytest.raises(CustomException, match="has no samples"):
        GunDetectionDataset(split_file, tmp_path)


def _two_size_loader(tmp_path: Path) -> DataLoader:
    split_file, root = _make_split(
        tmp_path,
        [
            ("a", (200, 100), [[10, 20, 50, 60]], RED),
            ("b", (120, 80), [[5, 5, 40, 30], [50, 10, 100, 70]], RED),
        ],
    )
    return DataLoader(GunDetectionDataset(split_file, root), batch_size=2, collate_fn=detection_collate)


def test_dataloader_batches_different_sizes(tmp_path: Path) -> None:
    images, targets = next(iter(_two_size_loader(tmp_path)))

    assert len(images) == len(targets) == 2
    assert images[0].shape != images[1].shape
    assert targets[1]["boxes"].shape == (2, 4)


@pytest.mark.slow
def test_model_accepts_batch(tmp_path: Path) -> None:
    """Smoke test of the whole data contract: if Faster R-CNN returns losses, the format is right."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    # weights=None: no download; small min/max size keeps the CPU forward pass fast
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES, min_size=128, max_size=256
    )
    model.train()
    images, targets = next(iter(_two_size_loader(tmp_path)))

    losses = model(images, targets)

    assert set(losses) == {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    assert all(torch.isfinite(value) for value in losses.values())
