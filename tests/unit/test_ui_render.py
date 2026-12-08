import io

from PIL import Image

from object_detection_with_fasterrcnn.ui.client import UiDetection
from object_detection_with_fasterrcnn.ui.render import (
    BOX_COLOR,
    MAX_SIDE,
    draw_detections,
    encode_jpeg,
    filter_detections,
    prepare_image,
)


def test_prepare_downscales_large_images_keeping_aspect() -> None:
    out = prepare_image(Image.new("RGB", (2666, 2000)))
    assert out.size == (MAX_SIDE, 1000)


def test_prepare_keeps_small_images() -> None:
    assert prepare_image(Image.new("RGB", (549, 364))).size == (549, 364)


def test_prepare_converts_to_rgb() -> None:
    assert prepare_image(Image.new("RGBA", (20, 10))).mode == "RGB"


def test_encode_jpeg_round_trip() -> None:
    data = encode_jpeg(Image.new("RGB", (40, 30)))
    assert data[:2] == b"\xff\xd8"  # JPEG magic bytes
    assert Image.open(io.BytesIO(data)).size == (40, 30)


def test_filter_detections_by_score() -> None:
    detections = [UiDetection(box=(0, 0, 1, 1), score=0.9), UiDetection(box=(0, 0, 1, 1), score=0.6)]
    assert [d.score for d in filter_detections(detections, 0.7)] == [0.9]


def test_draw_returns_a_copy_with_the_box() -> None:
    image = Image.new("RGB", (100, 100), color=(0, 0, 0))
    out = draw_detections(image, [UiDetection(box=(10, 10, 50, 50), score=0.9)])

    assert out.getpixel((10, 40)) == BOX_COLOR  # left edge of the box
    assert image.getpixel((10, 40)) == (0, 0, 0)  # the input was not modified


def test_draw_with_no_detections_changes_nothing() -> None:
    image = Image.new("RGB", (60, 40), color=(5, 5, 5))
    assert draw_detections(image, []).tobytes() == image.tobytes()


def test_draw_survives_a_box_touching_the_top_edge() -> None:
    out = draw_detections(Image.new("RGB", (80, 60)), [UiDetection(box=(0, 0, 30, 30), score=0.5)])
    assert out.size == (80, 60)
