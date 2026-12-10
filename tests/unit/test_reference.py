import json
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from object_detection_with_fasterrcnn.monitoring.features import FEATURE_COLUMNS, record_features
from object_detection_with_fasterrcnn.monitoring.reference import build_reference, load_test_samples, reference_row
from object_detection_with_fasterrcnn.utils.image_utils import decode_image_bytes


class _FakeDetector:
    score_threshold = 0.5

    def __init__(self, scores=(0.9, 0.7)):
        self.scores = scores
        self.seen_shapes = []

    def predict(self, image):
        self.seen_shapes.append(image.shape)
        return [SimpleNamespace(score=s) for s in self.scores]


def _write_image(path, size=(40, 30), colour="gray", fmt="JPEG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path, format=fmt)


@pytest.fixture
def split(tmp_path):
    raw = tmp_path / "raw_data"
    _write_image(raw / "Images" / "1.jpeg", size=(40, 30), colour="black")
    _write_image(raw / "Images" / "2.jpeg", size=(60, 20), colour="white")
    test_file = tmp_path / "test.json"
    samples = [
        {"stem": "1", "image": "Images/1.jpeg", "label": "Labels/1.txt"},
        {"stem": "2", "image": "Images/2.jpeg", "label": "Labels/2.txt"},
    ]
    test_file.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return test_file, raw


def test_load_test_samples_reads_the_split(split):
    test_file, _ = split
    assert [s["stem"] for s in load_test_samples(test_file)] == ["1", "2"]


def test_load_test_samples_rejects_an_empty_split(tmp_path):
    empty = tmp_path / "test.json"
    empty.write_text(json.dumps({"samples": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="No samples"):
        load_test_samples(empty)


def test_one_row_per_image_with_the_shared_columns(split):
    test_file, raw = split
    df = build_reference(load_test_samples(test_file), raw, _FakeDetector())

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df.columns) == ["stem", *FEATURE_COLUMNS]
    assert list(df["stem"]) == ["1", "2"]


def test_values_come_from_each_image_and_the_detector(split):
    test_file, raw = split
    df = build_reference(load_test_samples(test_file), raw, _FakeDetector(scores=(0.9, 0.7))).set_index("stem")

    assert df.loc["1", "width"] == 40.0
    assert df.loc["2", "aspect_ratio"] == pytest.approx(3.0)
    assert df.loc["1", "brightness"] < df.loc["2", "brightness"]  # black vs white
    assert df.loc["1", "count"] == 2.0
    assert df.loc["1", "mean_score"] == pytest.approx(0.8)
    assert df.loc["1", "score_threshold"] == 0.5


def test_reference_row_matches_what_the_api_would_log(split):
    """The whole point: the same bytes give the same numbers as production."""
    _, raw = split
    data = (raw / "Images" / "1.jpeg").read_bytes()
    detector = _FakeDetector()

    api_side = record_features(decode_image_bytes(data=data), [0.9, 0.7], 0.5)
    assert reference_row(data, detector) == pytest.approx(api_side)


def test_detector_receives_the_decoded_array_like_in_the_api(split):
    test_file, raw = split
    detector = _FakeDetector()
    build_reference(load_test_samples(test_file), raw, detector)

    assert detector.seen_shapes[0][:2] == (30, 40)  # height, width of image 1


def test_missing_image_fails_loudly(split):
    test_file, raw = split
    (raw / "Images" / "2.jpeg").unlink()
    with pytest.raises(FileNotFoundError, match="2.jpeg"):
        build_reference(load_test_samples(test_file), raw, _FakeDetector())


def test_no_detections_still_gives_a_row(split):
    test_file, raw = split
    df = build_reference(load_test_samples(test_file), raw, _FakeDetector(scores=()))
    assert (df["count"] == 0.0).all()
