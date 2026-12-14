"""Model capabilities shared by CLI and library callers."""

from dataclasses import dataclass
from types import MappingProxyType

from .checkpoints import Checkpoint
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
    checkpoint: Checkpoint | None = None


SPANDREL_TILE_SIZE = 256
SPANDREL_TILE_CONTEXT = 32


def _spandrel_model(
    model_id: str, label: str, scale: int, filename: str, base_url: str, sha256: str,
) -> ModelSpec:
    return ModelSpec(
        'spandrel', model_id, label, scale, (scale,), 'FP32',
        f'{SPANDREL_TILE_SIZE}px with {SPANDREL_TILE_CONTEXT}px context',
        Checkpoint(filename, base_url + filename, sha256),
    )


_SWINIR_RELEASE = 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/'


_SPANDREL_MODELS = (
    _spandrel_model(
        'nmkd-superscale-4x', 'NMKD Superscale 4x', 4, '4x_NMKD-Superscale-SP_178000_G.pth',
        'https://huggingface.co/notkenski/upscalers/resolve/0634f5fcfddaf0691743542329a4c4ae6f40c19e/',
        '1d1b0078fe71446e0469d8d4df59e96baa80d83cda600d68237d655830821bcc',
    ),
    _spandrel_model(
        'swinir-real-4x', 'SwinIR-M real-world 4x', 4, '003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth',
        _SWINIR_RELEASE, 'b9afb61e65e04eb7f8aba5095d070bbe9af28df76acd0c9405aeb33b814bcfc6',
    ),
    _spandrel_model(
        'swinir-classical-2x', 'SwinIR-M classical 2x', 2, '001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth',
        _SWINIR_RELEASE, 'ac6d4895f73aa1b3d563937e29dcedcfdff4d401280e248f23db3c6f68e8343b',
    ),
    _spandrel_model(
        'RealESRGAN_x4plus_anime_6B', 'Real-ESRGAN Anime 6B 4x', 4, 'RealESRGAN_x4plus_anime_6B.pth',
        'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/',
        'f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da',
    ),
)

MODELS = MappingProxyType({
    **{
        key: ModelSpec(
            'realesrgan', key, key, config.scale, SUPPORTED_SCALES, 'FP32',
            'off' if REALESRGAN_TILE_SIZE == 0 else str(REALESRGAN_TILE_SIZE),
        )
        for key, config in REALESRGAN_MODELS.items()
    },
    'cunet': ModelSpec('waifu2x', 'cunet', 'Waifu2x (CUNET)', 2, SUPPORTED_SCALES, 'backend default', 'auto'),
    **{model.model_id: model for model in _SPANDREL_MODELS},
})

DEFAULT_MODELS = MappingProxyType({
    'realesrgan': DEFAULT_REALESRGAN_MODEL,
    'waifu2x': 'cunet',
    'spandrel': 'swinir-real-4x',
})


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
