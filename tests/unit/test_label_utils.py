import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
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
