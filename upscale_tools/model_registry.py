"""Model capabilities shared by CLI and library callers."""

from dataclasses import dataclass
from types import MappingProxyType

from .constants import DEFAULT_REALESRGAN_MODEL, REALESRGAN_MODELS, REALESRGAN_TILE_SIZE, SUPPORTED_SCALES


@dataclass(frozen=True)
class ModelSpec:
    engine: str
    model_id: str
    label: str
    native_scale: int
    output_scales: tuple[int, ...]
    precision: str
    tiling: str


MODELS = MappingProxyType({
    **{
        key: ModelSpec(
            'realesrgan', key, key, config.scale, SUPPORTED_SCALES, 'FP32',
            'off' if REALESRGAN_TILE_SIZE == 0 else str(REALESRGAN_TILE_SIZE),
        )
        for key, config in REALESRGAN_MODELS.items()
    },
    'cunet': ModelSpec('waifu2x', 'cunet', 'Waifu2x (CUNET)', 2, SUPPORTED_SCALES, 'backend default', 'auto'),
})

DEFAULT_MODELS = MappingProxyType({'realesrgan': DEFAULT_REALESRGAN_MODEL, 'waifu2x': 'cunet'})


def resolve_model(engine: str, model_id: str | None, scale: int) -> ModelSpec:
    """Resolve a checkpoint and validate its delivered output scale."""
    if engine not in DEFAULT_MODELS:
        raise ValueError(f'Unknown upscaling engine: {engine}')
    selected = DEFAULT_MODELS[engine] if model_id is None else model_id
    model = MODELS.get(selected)
    if model is None or model.engine != engine:
        choices = ', '.join(key for key, spec in MODELS.items() if spec.engine == engine)
        raise ValueError(f'Unknown model: {selected}. Choose from: {choices}')
    if scale not in model.output_scales:
        choices = ' or '.join(str(value) for value in model.output_scales)
        raise ValueError(f'Scale must be {choices}, got {scale}')
    return model
