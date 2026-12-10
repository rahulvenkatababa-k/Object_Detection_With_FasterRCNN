import json
import math

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from object_detection_with_fasterrcnn.monitoring.features import image_features, prediction_features

IMAGE_KEYS = {"width", "height", "aspect_ratio", "brightness", "contrast", "sharpness"}


def _checkerboard(size: int = 64, cell: int = 8) -> Image.Image:
    img = Image.new("L", (size, size))
    img.putdata([255 if ((x // cell) + (y // cell)) % 2 else 0 for y in range(size) for x in range(size)])
    return img.convert("RGB")


# ---------- image_features ----------


def test_returns_exactly_the_expected_keys():
    assert set(image_features(_checkerboard())) == IMAGE_KEYS


def test_all_values_are_plain_floats_and_json_serialisable():
    feats = image_features(_checkerboard())
    assert all(type(v) is float for v in feats.values())
    json.dumps(feats)


def test_size_and_aspect_ratio():
    feats = image_features(Image.new("RGB", (200, 100)))
    assert feats["width"] == 200.0
    assert feats["height"] == 100.0
    assert feats["aspect_ratio"] == 2.0


@pytest.mark.parametrize(("colour", "expected"), [("black", 0.0), ("white", 255.0)])
def test_uniform_image_has_known_brightness_and_no_contrast_or_edges(colour, expected):
    feats = image_features(Image.new("RGB", (32, 32), colour))
    assert feats["brightness"] == pytest.approx(expected)
    assert feats["contrast"] == pytest.approx(0.0)
    assert feats["sharpness"] == pytest.approx(0.0)


def test_darker_image_has_lower_brightness():
    original = _checkerboard()
    darker = ImageEnhance.Brightness(original).enhance(0.3)
    assert image_features(darker)["brightness"] < image_features(original)["brightness"]


def test_lower_contrast_image_has_lower_contrast():
    original = _checkerboard()
    washed_out = ImageEnhance.Contrast(original).enhance(0.3)
    assert image_features(washed_out)["contrast"] < image_features(original)["contrast"]


def test_blur_reduces_sharpness():
    original = _checkerboard()
    blurred = original.filter(ImageFilter.GaussianBlur(radius=3))
    assert image_features(blurred)["sharpness"] < image_features(original)["sharpness"]


def test_sharpness_uses_float_maths_not_uint8_wraparound():
    # A single bright pixel on black: the centre term is -4 * 255 = -1020.
    # On uint8 that would wrap around and give a wrong, smaller variance.
    img = Image.new("L", (5, 5), 0)
    img.putpixel((2, 2), 255)
    feats = image_features(img.convert("RGB"), analysis_side=None)
    # Laplacian over the 3x3 interior: centre -1020, its 4 neighbours +255, 4 corners 0.
    values = [-1020.0] + [255.0] * 4 + [0.0] * 4
    mean = sum(values) / len(values)
    expected = sum((v - mean) ** 2 for v in values) / len(values)
    assert feats["sharpness"] == pytest.approx(expected)


def test_sharpness_is_comparable_across_resolutions():
    # Same scene at 1024 px and 2048 px: both are measured at 512 px, so they match.
    small = _checkerboard(size=1024, cell=64)
    large = small.resize((2048, 2048), Image.Resampling.NEAREST)
    s_small = image_features(small)["sharpness"]
    s_large = image_features(large)["sharpness"]
    assert s_large == pytest.approx(s_small, rel=0.25)


def test_size_features_come_from_the_original_not_the_analysis_copy():
    feats = image_features(Image.new("RGB", (2000, 1000), "gray"))
    assert (feats["width"], feats["height"]) == (2000.0, 1000.0)


def test_accepts_numpy_arrays_like_the_api_decoder_returns():
    pil = _checkerboard()
    array = np.asarray(pil)  # HxWx3 uint8
    assert image_features(array) == pytest.approx(image_features(pil))


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_accepts_non_rgb_modes(mode):
    feats = image_features(_checkerboard().convert(mode))
    assert set(feats) == IMAGE_KEYS
    assert all(math.isfinite(v) for v in feats.values())


@pytest.mark.parametrize("size", [(1, 1), (2, 2), (2, 10)])
def test_tiny_images_do_not_crash(size):
    feats = image_features(Image.new("RGB", size, "white"))
    assert feats["sharpness"] == 0.0


# ---------- prediction_features ----------


def test_no_detections_gives_zeros():
    assert prediction_features([]) == {"count": 0.0, "max_score": 0.0, "mean_score": 0.0}


def test_scores_are_summarised():
    feats = prediction_features([0.9, 0.6])
    assert feats["count"] == 2.0
    assert feats["max_score"] == pytest.approx(0.9)
    assert feats["mean_score"] == pytest.approx(0.75)


def test_prediction_values_are_plain_floats():
    feats = prediction_features((0.8,))
    assert all(type(v) is float for v in feats.values())
    json.dumps(feats)


# ---------- boundary ----------


def test_feature_module_does_not_import_torch():
    import subprocess
    import sys

    code = (
        "import sys; import object_detection_with_fasterrcnn.monitoring.features; "
        "bad = [m for m in ('torch', 'torchvision', 'cv2') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
