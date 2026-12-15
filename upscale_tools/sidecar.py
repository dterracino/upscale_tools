"""Versioned JSON metadata for a completed CLI output."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

from .constants import REALESRGAN_MODELS
from .upscale_session import UpscaleRequest, UpscaleResult


class ImageMetadata(TypedDict):
    filename: str
    width: int
    height: int
    format: str | None
    byte_length: int
    has_alpha: bool


class UpscaleMetadata(TypedDict):
    backend: str
    model: str
    checkpoint: str | None
    checkpoint_sha256: str | None
    device: str
    scale: int
    native_scale: int
    precision: str
    tiling: str
    noise: int | None
    tta: bool | None


class EnhancementMetadata(TypedDict):
    strength: int
    back_projection: bool


class BackgroundMetadata(TypedDict):
    backend: str
    model: str
    alpha_matting: bool
    alpha_matting_foreground_threshold: int | None
    alpha_matting_background_threshold: int | None
    alpha_matting_erode_size: int | None


class Sidecar(TypedDict):
    schema_version: int
    upscale_tools_version: str
    input: ImageMetadata
    output: ImageMetadata
    upscale: UpscaleMetadata | None
    enhancement: EnhancementMetadata | None
    background_removal: BackgroundMetadata | None
    jpeg_quality: int | None
    timings_seconds: dict[str, float]


def upscale_metadata(result: UpscaleResult, request: UpscaleRequest) -> UpscaleMetadata:
    model = result.model
    checkpoint = model.checkpoint
    filename = checkpoint.filename if checkpoint is not None else None
    if model.engine == 'realesrgan':
        filename = REALESRGAN_MODELS[model.model_id].url.rsplit('/', 1)[-1]
    uses_waifu2x = model.engine == 'waifu2x'
    return UpscaleMetadata(
        backend=model.engine, model=model.model_id, checkpoint=filename,
        checkpoint_sha256=checkpoint.sha256 if checkpoint is not None else None,
        device=result.device, scale=result.scale, native_scale=model.native_scale,
        precision=model.precision, tiling=model.tiling,
        noise=request.noise if uses_waifu2x else None, tta=request.tta if uses_waifu2x else None,
    )


def sidecar_path(output: Path) -> Path:
    """Append .json to the full output filename, including its image suffix."""
    return output.with_name(f'{output.name}.json')


def write_sidecar(destination: Path, metadata: Sidecar) -> None:
    """Publish UTF-8 JSON atomically after serialization succeeds."""
    payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    with NamedTemporaryFile(dir=destination.parent, prefix='.upscale-', suffix='.tmp', delete=False) as file:
        staging = Path(file.name)
    try:
        staging.write_text(payload, encoding='utf-8')
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)
