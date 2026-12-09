"""Controlled robustness transformation operators matching verified M2 research protocol.

Exact settings verified from `notebooks/resnet-50/04_resnet50_shortcut_analysis.ipynb` Cell 4:
- JPEG re-encoding (`J01` Q95, `J02` Q75, `J03` Q50):
    Pillow JPEG encoder, subsampling=0 (4:4:4), optimize=False, progressive=False,
    native dimensions preserved, decoded back to RGB.
- Resolution scaling (`R01` 0.75x, `R02` 0.50x, `R03` 0.25x):
    target_size = (max(1, round(width * scale)), max(1, round(height * scale))),
    Image.Resampling.BILINEAR, no additional lossy re-encoding.
- Combined (`Resolution -> JPEG`):
    Explicitly marked EXPERIMENTAL (not validated as an M2 evaluation condition).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any

from PIL import Image

from app.core.exceptions import InvalidParameterError

M2_JPEG_QUALITIES: tuple[int, ...] = (95, 75, 50)
M2_RESOLUTION_SCALES: tuple[float, ...] = (0.75, 0.50, 0.25)

M2_JPEG_SETTINGS: dict[str, Any] = {
    "encoder": "Pillow",
    "subsampling": 0,
    "optimize": False,
    "progressive": False,
    "preserve_native_dimensions": True,
}

M2_RESOLUTION_SETTINGS: dict[str, Any] = {
    "interpolation": "BILINEAR",
    "rounding": "python_round",
    "minimum_dimension": 1,
    "additional_reencoding": False,
}


@dataclass(frozen=True)
class TransformationSpec:
    """Requested controlled image perturbation specification."""

    condition_id: str
    transformation_type: str  # "jpeg", "resolution", "combined"
    label: str
    jpeg_quality: int | None = None
    resolution_scale: float | None = None
    is_experimental: bool = False

    def params_dict(self) -> dict[str, Any]:
        if self.transformation_type == "jpeg":
            return {
                "quality": self.jpeg_quality,
                **M2_JPEG_SETTINGS,
            }
        if self.transformation_type == "resolution":
            return {
                "scale": self.resolution_scale,
                **M2_RESOLUTION_SETTINGS,
            }
        return {
            "order": "resolution_then_jpeg",
            "scale": self.resolution_scale,
            "quality": self.jpeg_quality,
            "jpeg_settings": M2_JPEG_SETTINGS,
            "resolution_settings": M2_RESOLUTION_SETTINGS,
        }


@dataclass(frozen=True)
class TransformedCopy:
    """Resulting transformed RGB image copy and preview payload (original remains untouched)."""

    spec: TransformationSpec
    rgb_image: Image.Image
    width: int
    height: int
    encoded_size_bytes: int
    preview_data_url: str


PREDEFINED_CONDITIONS: dict[str, TransformationSpec] = {
    "jpeg_q95": TransformationSpec(
        condition_id="J01",
        transformation_type="jpeg",
        label="JPEG Q95",
        jpeg_quality=95,
        is_experimental=False,
    ),
    "jpeg_q75": TransformationSpec(
        condition_id="J02",
        transformation_type="jpeg",
        label="JPEG Q75",
        jpeg_quality=75,
        is_experimental=False,
    ),
    "jpeg_q50": TransformationSpec(
        condition_id="J03",
        transformation_type="jpeg",
        label="JPEG Q50",
        jpeg_quality=50,
        is_experimental=False,
    ),
    "res_075": TransformationSpec(
        condition_id="R01",
        transformation_type="resolution",
        label="Resolution 0.75×",
        resolution_scale=0.75,
        is_experimental=False,
    ),
    "res_050": TransformationSpec(
        condition_id="R02",
        transformation_type="resolution",
        label="Resolution 0.50×",
        resolution_scale=0.50,
        is_experimental=False,
    ),
    "res_025": TransformationSpec(
        condition_id="R03",
        transformation_type="resolution",
        label="Resolution 0.25×",
        resolution_scale=0.25,
        is_experimental=False,
    ),
}


def build_transformation_spec(
    *,
    preset: str | None = None,
    jpeg_quality: int | None = None,
    resolution_scale: float | None = None,
) -> TransformationSpec:
    """Resolve and validate either a documented M2 condition preset or explicit parameters."""
    if preset:
        key = preset.strip().lower()
        if key not in PREDEFINED_CONDITIONS:
            raise InvalidParameterError(
                f"Unknown transformation preset '{preset}'. "
                f"Valid presets: {', '.join(sorted(PREDEFINED_CONDITIONS))}."
            )
        return PREDEFINED_CONDITIONS[key]

    has_jpeg = jpeg_quality is not None
    has_res = resolution_scale is not None and resolution_scale < 1.0

    if not has_jpeg and not has_res:
        raise InvalidParameterError(
            "Provide either a documented preset, a jpeg_quality (95/75/50), "
            "or a resolution_scale (0.75/0.50/0.25)."
        )

    if has_jpeg and jpeg_quality not in M2_JPEG_QUALITIES:
        raise InvalidParameterError(
            f"Unsupported jpeg_quality={jpeg_quality}. Supported M2 levels: {list(M2_JPEG_QUALITIES)}."
        )
    if has_res and resolution_scale not in M2_RESOLUTION_SCALES:
        raise InvalidParameterError(
            f"Unsupported resolution_scale={resolution_scale}. "
            f"Supported M2 scales: {list(M2_RESOLUTION_SCALES)}."
        )

    if has_jpeg and not has_res:
        return PREDEFINED_CONDITIONS[f"jpeg_q{jpeg_quality}"]
    if has_res and not has_jpeg:
        scale_key = f"res_{int(round((resolution_scale or 1.0) * 100)):03d}"
        return PREDEFINED_CONDITIONS[scale_key]

    # Combined condition (explicitly experimental; not validated in M2)
    return TransformationSpec(
        condition_id=f"EXP_R{int(round((resolution_scale or 1.0) * 100)):03d}_Q{jpeg_quality}",
        transformation_type="combined",
        label=f"Experimental: {resolution_scale:.2f}× + JPEG Q{jpeg_quality}",
        jpeg_quality=jpeg_quality,
        resolution_scale=resolution_scale,
        is_experimental=True,
    )


def _encode_preview_data_url(image: Image.Image, max_preview_edge: int = 720) -> str:
    """Create a browser preview PNG data URL (preview ONLY; inference uses full transformed copy)."""
    preview = image.copy()
    preview.thumbnail((max_preview_edge, max_preview_edge), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def apply_transformation(
    original_rgb: Image.Image,
    spec: TransformationSpec,
    include_preview: bool = True,
) -> TransformedCopy:
    """Apply a controlled perturbation to a separate copy of `original_rgb` without mutating it."""
    if original_rgb.mode != "RGB":
        raise InvalidParameterError("Transformation operator expects a decoded RGB image.")

    working = original_rgb.copy()
    encoded_bytes_len = 0

    if spec.transformation_type in {"resolution", "combined"} and spec.resolution_scale is not None:
        width, height = working.size
        target_size = (
            max(1, round(width * float(spec.resolution_scale))),
            max(1, round(height * float(spec.resolution_scale))),
        )
        working = working.resize(target_size, resample=Image.Resampling.BILINEAR)

    if spec.transformation_type in {"jpeg", "combined"} and spec.jpeg_quality is not None:
        buf = io.BytesIO()
        working.save(
            buf,
            format="JPEG",
            quality=int(spec.jpeg_quality),
            subsampling=0,
            optimize=False,
            progressive=False,
        )
        encoded_bytes_len = buf.tell()
        buf.seek(0)
        with Image.open(buf) as decoded:
            decoded.load()
            working = decoded.convert("RGB")
    else:
        # Measure lossless PNG representation size for reporting
        buf = io.BytesIO()
        working.save(buf, format="PNG")
        encoded_bytes_len = buf.tell()

    preview_url = _encode_preview_data_url(working) if include_preview else ""
    return TransformedCopy(
        spec=spec,
        rgb_image=working,
        width=working.size[0],
        height=working.size[1],
        encoded_size_bytes=encoded_bytes_len,
        preview_data_url=preview_url,
    )
