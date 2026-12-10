"""Checks and cleans an uploaded crop before anything else sees it."""

from __future__ import annotations

import io

from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 40_000_000  # refuse decompression bombs
MAX_SIDE = 1024  # plenty for recognition, small enough to send quickly

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def prepare_image(data: bytes, max_bytes: int) -> bytes:
    """Return the image as a fresh JPEG: resized, RGB, with no EXIF or other metadata."""
    if not data:
        raise ImageError(400, "The upload was empty.")
    if len(data) > max_bytes:
        raise ImageError(413, f"The image is larger than {max_bytes // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
        if fmt not in ALLOWED_FORMATS:
            raise ImageError(415, "Only JPEG, PNG and WebP images are accepted.")
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ImageError(413, "The image has too many pixels.")
            img = img.convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=88)  # a new file: EXIF and GPS tags are not copied
            return out.getvalue()
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise ImageError(415, "That file is not a readable image.")


def clean_label(label: str | None) -> str | None:
    """The browser's object label: keep only short plain words."""
    if not label:
        return None
    text = "".join(ch for ch in label.lower() if ch.isalpha() or ch == " ").strip()
    text = " ".join(text.split())[:40]
    return text or None
