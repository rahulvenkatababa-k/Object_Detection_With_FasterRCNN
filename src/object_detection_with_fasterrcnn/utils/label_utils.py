import math

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def parse_label_text(text: str) -> list[Box]:
    """Parse a label file: first line = box count N, then N lines of 'x1 y1 x2 y2'.

    Raises CustomException with a precise message for any format problem.
    Pure function: no file access, no logging.
    """
    lines = [line.strip() for line in text.strip().splitlines()]
    if not lines:
        raise CustomException("Label file is empty")

    try:
        count = int(lines[0])
    except ValueError:
        raise CustomException(f"First line must be an integer box count, got '{lines[0]}'") from None
    if count < 0:
        raise CustomException(f"Box count must be >= 0, got {count}")

    box_lines = [line for line in lines[1:] if line]  # tolerate blank lines between boxes
    if len(box_lines) != count:
        raise CustomException(f"Header says {count} box(es) but found {len(box_lines)} box line(s)")

    boxes: list[Box] = []
    for number, line in enumerate(box_lines, start=1):
        parts = line.split()
        if len(parts) != 4:
            raise CustomException(f"Box line {number} must have 4 values (x1 y1 x2 y2), got {len(parts)}: '{line}'")
        try:
            x1, y1, x2, y2 = (float(part) for part in parts)
        except ValueError:
            raise CustomException(f"Box line {number} has a non-numeric value: '{line}'") from None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise CustomException(f"Box line {number} has a non-finite value: '{line}'")
        boxes.append((x1, y1, x2, y2))

    return boxes


def check_box(box: Box, width: int, height: int, min_size: float) -> list[str]:
    """Return every problem with one box; an empty list means the box is valid.

    Does not raise: a bad box is a sample-level problem, not a crash.
    """
    x1, y1, x2, y2 = box
    problems: list[str] = []

    if x1 >= x2:
        problems.append(f"x1 ({x1}) must be < x2 ({x2})")
    if y1 >= y2:
        problems.append(f"y1 ({y1}) must be < y2 ({y2})")
    if min(box) < 0:
        problems.append(f"negative coordinate in {box}")
    if x2 > width:
        problems.append(f"x2 ({x2}) exceeds image width ({width})")
    if y2 > height:
        problems.append(f"y2 ({y2}) exceeds image height ({height})")
    # size only makes sense for a correctly oriented box; flipped boxes are already reported
    if x1 < x2 and y1 < y2 and (x2 - x1 < min_size or y2 - y1 < min_size):
        problems.append(f"box {x2 - x1}x{y2 - y1} is smaller than min_box_size ({min_size})")

    return problems
