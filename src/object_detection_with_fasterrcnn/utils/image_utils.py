from pathlib import Path

from PIL import Image

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException


def read_image_size(path: Path) -> tuple[int, int]:
    """Fully decode an image and return (width, height).

    load() decodes every pixel, so truncated files fail here, not mid-training.
    Raises CustomException for unreadable images. Pure: no logging.
    """
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
    except (OSError, ValueError, Image.DecompressionBombError) as e:  # UnidentifiedImageError is an OSError
        raise CustomException(f"Unreadable image '{path.name}': {e}", e) from e

    if width <= 0 or height <= 0:
        raise CustomException(f"Image '{path.name}' has invalid size {width}x{height}")
    return width, height
