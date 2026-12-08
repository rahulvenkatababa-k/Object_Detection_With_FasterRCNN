import io
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps

from object_detection_with_fasterrcnn.ui.client import UiDetection

MAX_SIDE = 1333  # Faster R-CNN resizes to at most 1333 px anyway; bigger uploads only cost bandwidth (and risk 413)
JPEG_QUALITY = 92
BOX_COLOR = (230, 57, 70)
TEXT_COLOR = (255, 255, 255)


def prepare_image(image: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """Upright, RGB, and no larger than the model will use."""
    upright = ImageOps.exif_transpose(image)  # phone photos store their rotation in EXIF
    rgb = upright.convert("RGB")
    longest = max(rgb.size)
    if longest <= max_side:
        return rgb
    scale = max_side / longest
    new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    return rgb.resize(new_size, Image.Resampling.LANCZOS)


def encode_jpeg(image: Image.Image, quality: int = JPEG_QUALITY) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def filter_detections(detections: Sequence[UiDetection], min_score: float) -> list[UiDetection]:
    return [d for d in detections if d.score >= min_score]


def draw_detections(image: Image.Image, detections: Sequence[UiDetection]) -> Image.Image:
    """Return a copy with boxes and score labels; the input image is never modified."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, round(max(canvas.size) / 300))
    font = ImageFont.load_default(size=max(12, round(max(canvas.size) / 40)))

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        draw.rectangle((x1, y1, x2, y2), outline=BOX_COLOR, width=line_width)

        label = f"gun {detection.score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = right - left, bottom - top
        label_y = y1 - text_h - 6 if y1 - text_h - 6 >= 0 else y1  # inside the box when there's no room above
        draw.rectangle((x1, label_y, x1 + text_w + 6, label_y + text_h + 6), fill=BOX_COLOR)
        draw.text((x1 + 3 - left, label_y + 3 - top), label, fill=TEXT_COLOR, font=font)

    return canvas
