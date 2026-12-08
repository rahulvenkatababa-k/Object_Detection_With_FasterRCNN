import io
from pathlib import Path

import cv2
import numpy as np
import torch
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


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 RGB array -> float32 3xHxW tensor in [0, 1].

    No resizing or normalization: torchvision detection models do both internally.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise CustomException(f"Expected a uint8 HxWx3 image, got dtype={image.dtype}, shape={image.shape}")
    # ascontiguousarray: flipped arrays have negative strides, which torch.from_numpy rejects
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255.0)


class InvalidImageError(CustomException):
    """The input is not decodable image: the callers fault not ours..."""


def decode_image_bytes(data: bytes) -> np.ndarray:
    if not data:
        raise InvalidImageError(f"Can not decode empty image byte buffer: {len(data)!r} bytes")
    buffer = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImageError(f"Input bytes cannot be decoded into a valid image: {len(data)!r} bytes")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb


class ImageTooLargeError(CustomException):
    """A real image, but with too many pixels to decode safely (a decompression bomb)."""


ALLOWED_IMAGE_FORMATS = ("JPEG", "PNG")


def check_image_pixels(data: bytes, max_pixels: int) -> tuple[int, int]:
    """Read only the image header and reject images with too many pixels, before decoding anything.

    Returns (width, height).
    """
    if not data:
        raise InvalidImageError("Cannot read an empty image byte buffer")

    try:
        # Image.open is lazy: it reads the header and stops. No pixels are decoded here.
        with Image.open(io.BytesIO(data), formats=ALLOWED_IMAGE_FORMATS) as img:
            width, height = img.size
    except Image.DecompressionBombError as exc:
        # Pillow's own safety net for absurd sizes
        raise ImageTooLargeError("Image has far too many pixels to decode safely") from exc
    except OSError as exc:
        # UnidentifiedImageError (not a JPEG/PNG) is a subclass of OSError
        raise InvalidImageError("Input bytes cannot be decoded as a JPEG or PNG image") from exc

    if width * height > max_pixels:
        raise ImageTooLargeError(
            f"Image is {width}x{height} ({width * height:,} pixels); the maximum is {max_pixels:,} pixels"
        )
    return width, height
