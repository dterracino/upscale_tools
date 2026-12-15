"""Validated wire requests and shared deployment settings."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..constants import DEFAULT_BG_MODEL, DEFAULT_ENHANCE_STRENGTH, DEFAULT_JPEG_QUALITY, DEFAULT_REALESRGAN_MODEL, REMBG_MODELS
from ..model_registry import MODELS, resolve_model


class _Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Attachment(_Settings):
    file_id: str = Field(min_length=1, max_length=256)
    download_url: str = Field(min_length=1, max_length=8192)
    mime_type: str | SkipJsonSchema[None] = None
    file_name: str | SkipJsonSchema[None] = Field(default=None, max_length=256)


class UpscaleOptions(_Settings):
    scale: Literal[2, 4]
    model: str = DEFAULT_REALESRGAN_MODEL
    noise: Annotated[int, Field(ge=0, le=3)] | None = None
    tta: bool | None = None


class EnhanceOptions(_Settings):
    strength: int = Field(default=DEFAULT_ENHANCE_STRENGTH, ge=0, le=100)
    back_projection: bool = True


class BackgroundOptions(_Settings):
    model: str = DEFAULT_BG_MODEL
    alpha_matting: bool = False


class Operations(_Settings):
    upscale: UpscaleOptions | None = None
    enhance: EnhanceOptions | None = None
    remove_background: BackgroundOptions | None = None

    @model_validator(mode='after')
    def check_operations(self) -> Self:
        if self.upscale is None and self.remove_background is None:
            raise ValueError('Choose upscaling or background removal.')
        if self.enhance is not None and self.upscale is None:
            raise ValueError('Enhancement requires upscaling.')
        return self


class OutputOptions(_Settings):
    format: Literal['png', 'webp', 'jpeg'] = 'png'
    jpeg_quality: Annotated[int, Field(ge=0, le=100)] | None = None
    preview: bool = False

    @model_validator(mode='after')
    def check_quality(self) -> Self:
        if self.jpeg_quality is not None and self.format != 'jpeg':
            raise ValueError('JPEG quality requires JPEG output.')
        return self

    @property
    def quality(self) -> int:
        return DEFAULT_JPEG_QUALITY if self.jpeg_quality is None else self.jpeg_quality


class JobOptions(_Settings):
    operations: Operations
    output: OutputOptions = OutputOptions()


class ServiceSettings(_Settings):
    owner: str = Field(default='local', min_length=1, max_length=100)
    output_directory: str | None = Field(default=None, min_length=1)
    attachment_policy: Literal['allowlist', 'public_https'] = 'allowlist'
    attachment_origins: tuple[str, ...] = ()
    fixture_directory: str | None = None
    models: tuple[str, ...] = tuple(key for key in MODELS if MODELS[key].engine != 'waifu2x')
    background_models: tuple[str, ...] = (DEFAULT_BG_MODEL, 'u2netp')
    queue_capacity: int = Field(default=16, ge=1)
    max_input_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    max_input_pixels: int = Field(default=1_000_000, ge=1)
    max_background_only_input_pixels: Annotated[int, Field(ge=1)] | None = None
    max_output_pixels: int = Field(default=8_000_000, ge=1)
    model_max_output_pixels: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    model_max_native_pixels: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    result_ttl_seconds: int = Field(default=86_400, ge=1)

    @classmethod
    def from_file(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding='utf-8-sig')) if path.is_file() else cls()

    @model_validator(mode='after')
    def check_models(self) -> Self:
        if any(model not in MODELS for model in (*self.models, *self.model_max_native_pixels, *self.model_max_output_pixels)):
            raise ValueError('Deployment contains an unknown upscaling model.')
        if any(model not in REMBG_MODELS for model in self.background_models):
            raise ValueError('Deployment contains an unknown background removal model.')
        return self

    def validate_job(self, job: JobOptions) -> None:
        upscale = job.operations.upscale
        if upscale is not None:
            if upscale.model not in self.models:
                raise ValueError('The requested upscaling model is not enabled.')
            model = MODELS[upscale.model]
            resolve_model(model.engine, model.model_id, upscale.scale)
            if model.engine != 'waifu2x' and (upscale.noise is not None or upscale.tta is not None):
                raise ValueError('Noise and TTA options require Waifu2x.')
        background = job.operations.remove_background
        if background is not None and background.model not in self.background_models:
            raise ValueError('The requested background removal model is not enabled.')
        if background is not None and job.output.format == 'jpeg':
            raise ValueError('Background removal requires PNG or WebP output.')

    def input_pixel_limit(self, model_id: str, scale: int) -> int:
        model = MODELS[model_id]
        output_limit = min(self.max_output_pixels, self.model_max_output_pixels.get(model_id, self.max_output_pixels))
        native_limit = self.model_max_native_pixels.get(model_id, output_limit)
        return min(self.max_input_pixels, output_limit // scale**2, native_limit // model.native_scale**2)

    @property
    def background_only_input_pixel_limit(self) -> int:
        return min(self.max_input_pixels, self.max_background_only_input_pixels or self.max_input_pixels)
