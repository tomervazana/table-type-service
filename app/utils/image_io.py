# app/utils/image_io.py
from io import BytesIO
from typing import Any

from PIL import Image


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Load an image from raw bytes and normalize mode."""
    img = Image.open(BytesIO(image_bytes))
    # Force RGB to avoid model surprises
    return img.convert("RGB")