import numpy as np
import pytest
import torch

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.image_utils import image_to_tensor
from object_detection_with_fasterrcnn.utils.label_utils import check_box, parse_label_text


def test_parse_real_sample() -> None:
    assert parse_label_text("2\n6 64 157 147\n54 7 192 83\n") == [(6, 64, 157, 147), (54, 7, 192, 83)]


def test_parse_zero_boxes() -> None:
    assert parse_label_text("0\n") == []


def test_parse_tolerates_blank_lines_and_floats() -> None:
    assert parse_label_text("1\n\n1.5 2 3 4.0\n\n\n") == [(1.5, 2.0, 3.0, 4.0)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "empty"),
        ("   \n\n", "empty"),
        ("abc\n", "integer box count"),
        ("-1\n", ">= 0"),
        ("2\n1 2 3 4\n", "says 2 box"),
        ("0\n1 2 3 4\n", "says 0 box"),
        ("1\n1 2 3\n", "must have 4 values"),
        ("1\n1 2 x 4\n", "non-numeric"),
        ("1\n1 2 nan 4\n", "non-finite"),
    ],
)
def test_parse_invalid(text: str, expected: str) -> None:
    with pytest.raises(CustomException, match=expected):
        parse_label_text(text)


def test_check_box_valid() -> None:
    assert check_box((10, 10, 50, 50), width=100, height=100, min_size=1) == []


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((50, 10, 10, 50), "x1 .* must be < x2"),
        ((10, 50, 50, 10), "y1 .* must be < y2"),
        ((-1, 10, 50, 50), "negative coordinate"),
        ((10, 10, 150, 50), "exceeds image width"),
        ((10, 10, 50, 150), "exceeds image height"),
        ((10, 10, 10.5, 50), "smaller than min_box_size"),
    ],
)
def test_check_box_problems(box, expected: str) -> None:
    problems = check_box(box, width=100, height=100, min_size=1)
    assert any(__import__("re").search(expected, p) for p in problems), problems


def test_image_to_tensor_shape_dtype_range() -> None:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    image[0, 0] = 0

    tensor = image_to_tensor(image)

    assert tensor.shape == (3, 100, 200)
    assert tensor.dtype == torch.float32
    assert tensor.min().item() == 0.0 and tensor.max().item() == 1.0


def test_image_to_tensor_accepts_flipped_array() -> None:
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)[:, ::-1]  # negative strides

    expected = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
    assert torch.equal(image_to_tensor(image), expected)


def test_image_to_tensor_rejects_wrong_input() -> None:
    with pytest.raises(CustomException, match="uint8 HxWx3"):
        image_to_tensor(np.zeros((10, 10), dtype=np.uint8))
