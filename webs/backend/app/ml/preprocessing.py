"""Independent image validation, safe decoding, and verified model preprocessing.

Preserves original uploaded bytes for SHA-256 hashing and format detection without trusting
client-supplied filenames, MIME types, or dimensions. Protects against decompression bombs.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

import torch
from PIL import Image, ImageFile, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from app.core.config import Settings
from app.core.exceptions import (
    CorruptImageError,
    ImageTooLargeError,
    UnsupportedImageError,
)
from app.ml.adapters.base import PreprocessSpec

SUPPORTED_PIL_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})

_INTERPOLATION_MAP: dict[str, InterpolationMode] = {
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
    "nearest": InterpolationMode.NEAREST,
    "lanczos": InterpolationMode.LANCZOS,
}

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


@dataclass(frozen=True)
class ValidatedImage:
    """Validated decoded RGB image plus immutable metadata from original bytes."""

    filename: str
    sha256: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    rgb_image: Image.Image


def sanitize_filename(raw_name: str | None) -> str:
    """Return a safe basename string without directory traversal characters."""
    if not raw_name:
        return "uploaded_image"
    basename = raw_name.replace("\\", "/").split("/")[-1].strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", basename).strip(" .")
    return (cleaned[:180] or "uploaded_image") if cleaned else "uploaded_image"


def validate_and_decode_image(
    raw_bytes: bytes,
    filename: str | None,
    settings: Settings,
) -> ValidatedImage:
    """Independently validate raw uploaded file bytes and decode into an RGB PIL Image."""
    if not raw_bytes:
        raise CorruptImageError("Uploaded image file is empty.")

    size_bytes = len(raw_bytes)
    if size_bytes > settings.max_image_bytes:
        max_mb = settings.max_image_bytes / (1024 * 1024)
        raise ImageTooLargeError(
            f"Image file size ({size_bytes} bytes) exceeds maximum allowed limit ({max_mb:.1f} MiB)."
        )

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    safe_name = sanitize_filename(filename)

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    ImageFile.LOAD_TRUNCATED_IMAGES = False

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_format = (img.format or "").upper()
            if not detected_format or detected_format not in SUPPORTED_PIL_FORMATS:
                raise UnsupportedImageError(
                    f"Unsupported image format '{detected_format or 'UNKNOWN'}'. "
                    f"Supported formats: {', '.join(sorted(SUPPORTED_PIL_FORMATS))}."
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise CorruptImageError("Decoded image has invalid zero or negative dimensions.")

            if width > settings.max_image_dimension or height > settings.max_image_dimension:
                raise ImageTooLargeError(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed edge "
                    f"({settings.max_image_dimension}px)."
                )

            if width * height > settings.max_image_pixels:
                raise ImageTooLargeError(
                    f"Image pixel count ({width * height}) exceeds safety limit "
                    f"({settings.max_image_pixels} pixels)."
                )

            # Force full decode to detect truncated or corrupted streams
            img.load()
            rgb_image = img.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("Image rejected by decompression-bomb protection limit.") from exc
    except (UnsupportedImageError, ImageTooLargeError, CorruptImageError):
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptImageError(
            "Unable to decode image content; the file appears corrupted or invalid."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated

    return ValidatedImage(
        filename=safe_name,
        sha256=sha256_hex,
        image_format=detected_format,
        width=width,
        height=height,
        size_bytes=size_bytes,
        rgb_image=rgb_image,
    )


def build_preprocess_transform(spec: PreprocessSpec) -> transforms.Compose:
    """Build exact torchvision preprocessing pipeline matching the model contract."""
    interp = _INTERPOLATION_MAP.get(spec.interpolation.lower())
    if interp is None:
        raise ValueError(f"Unsupported interpolation mode: {spec.interpolation}")

    return transforms.Compose(
        [
            transforms.Resize(
                size=spec.input_size,
                interpolation=interp,
                antialias=spec.antialias,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )


def preprocess_image(rgb_image: Image.Image, spec: PreprocessSpec) -> torch.Tensor:
    """Apply verified preprocessing to a decoded RGB PIL image and return `(1, C, H, W)` tensor."""
    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")
    pipeline = build_preprocess_transform(spec)
    tensor: torch.Tensor = pipeline(rgb_image)
    return tensor.unsqueeze(0)
