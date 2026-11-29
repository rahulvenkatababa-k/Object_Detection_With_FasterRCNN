from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.utils.common import read_yaml


def test_direct_raise_points_to_raising_function() -> None:
    with pytest.raises(CustomException) as exc_info:
        raise CustomException("boom")

    assert exc_info.value.function_name == "test_direct_raise_points_to_raising_function"
    assert exc_info.value.file_name == __file__


def _helper_that_fails() -> None:
    raise CustomException("bad input", stacklevel=2)


def test_stacklevel_points_to_helper_caller() -> None:
    with pytest.raises(CustomException) as exc_info:
        _helper_that_fails()

    assert exc_info.value.function_name == "test_stacklevel_points_to_helper_caller"


def test_wrapped_error_points_into_package_not_library(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("key: [unclosed\n", encoding="utf-8")

    with pytest.raises(CustomException) as exc_info:
        read_yaml(bad_file)

    exc = exc_info.value
    assert Path(exc.file_name).name == "common.py"  # not a file inside the yaml library
    assert exc.function_name == "read_yaml"
    assert "YAMLError" in str(exc) or "ScannerError" in str(exc) or "ParserError" in str(exc)


def test_message_contains_cause() -> None:
    try:
        int("not a number")
    except ValueError as e:
        exc = CustomException("conversion failed", e)

    assert "ValueError" in str(exc)
    assert "conversion failed" in str(exc)
