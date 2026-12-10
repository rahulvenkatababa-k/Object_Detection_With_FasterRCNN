import torch

from object_detection_with_fasterrcnn.utils.low_light import DarkenedDataset, darken


def _image() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(3, 40, 60)


def test_darken_keeps_shape_dtype_and_range():
    out = darken(_image())
    assert out.shape == (3, 40, 60)
    assert out.dtype == torch.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_brightness_scales_the_mean():
    image = _image()
    out = darken(image, brightness=0.35, blur_sigma=0.0)
    assert torch.allclose(out, image * 0.35)


def test_blur_lowers_pixel_to_pixel_variation():
    image = _image()
    sharp = darken(image, brightness=1.0, blur_sigma=0.0)
    blurred = darken(image, brightness=1.0, blur_sigma=2.0)
    assert blurred.diff(dim=2).abs().mean() < sharp.diff(dim=2).abs().mean()


def test_darken_is_deterministic():
    image = _image()
    assert torch.equal(darken(image), darken(image))


def test_darken_does_not_modify_the_input():
    image = _image()
    copy = image.clone()
    darken(image)
    assert torch.equal(image, copy)


class _Base(torch.utils.data.Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return torch.full((3, 8, 8), 0.8), {"image_id": index, "boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]])}


def test_darkened_dataset_keeps_length_and_targets():
    dark = DarkenedDataset(_Base(), brightness=0.5, blur_sigma=0.0)
    image, target = dark[1]

    assert len(dark) == 3
    assert target["image_id"] == 1
    assert torch.equal(target["boxes"], torch.tensor([[1.0, 1.0, 5.0, 5.0]]))
    assert torch.allclose(image, torch.full((3, 8, 8), 0.4))
