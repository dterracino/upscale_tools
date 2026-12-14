"""Load and run one configured upscaler without CLI or filesystem policy."""

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from .device_selection import CPU_DEVICE_ID, ComputeMode, select_gpu_id
from .model_registry import ModelSpec, resolve_model


@dataclass(frozen=True)
class UpscaleRequest:
    scale: int
    engine: str = 'realesrgan'
    model_id: str | None = None
    gpu_id: int | None = None
    noise: int = 0
    tta: bool = False
    mode: ComputeMode | None = None


@dataclass(frozen=True)
class UpscaleResult:
    image: Image.Image
    alpha: Image.Image | None
    model: ModelSpec
    scale: int
    device: str


class _Backend(Protocol):
    def load_model(self) -> None: ...

    def get_device_info(self) -> str: ...

    def upscale(
        self, image: Image.Image, alpha: Image.Image | None, /
    ) -> tuple[Image.Image, Image.Image | None]: ...


class UpscaleSession:
    """Own a loaded backend for sequential requests with the same settings."""

    def __init__(self, request: UpscaleRequest) -> None:
        self.request = request
        self.model = resolve_model(request.engine, request.model_id, request.scale)
        self._backend: _Backend
        if self.model.engine == 'realesrgan':
            from .upscaler import ImageUpscaler

            self._backend = ImageUpscaler(
                scale=request.scale, model_name=self.model.model_id, gpu_id=_cuda_gpu_id(request),
            )
        elif self.model.engine == 'waifu2x':
            from .waifu2x_upscaler import Waifu2xUpscaler

            self._backend = Waifu2xUpscaler(
                scale=request.scale, noise=request.noise, tta_mode=request.tta,
                gpu_id=request.gpu_id,
                mode=request.mode,
            )
        elif self.model.engine == 'spandrel':
            try:
                from .spandrel_upscaler import SpandrelUpscaler
            except ImportError as error:
                raise ImportError('Install the optional backend with pip install -e ".[spandrel]".') from error

            self._backend = SpandrelUpscaler(self.model, _cuda_gpu_id(request))
        else:
            raise ValueError(f'Unknown upscaling engine: {self.model.engine}')
        self._loaded = False

    @property
    def device(self) -> str:
        return self._backend.get_device_info()

    def load_model(self) -> None:
        if not self._loaded:
            self._backend.load_model()
            self._loaded = True

    def upscale(self, image: Image.Image, alpha: Image.Image | None = None) -> UpscaleResult:
        self.load_model()
        upscaled, upscaled_alpha = self._backend.upscale(image, alpha)
        expected_size = (image.width * self.request.scale, image.height * self.request.scale)
        if upscaled.size != expected_size:
            raise RuntimeError(f'{self.model.label} returned {upscaled.size}, expected {expected_size}')
        if upscaled_alpha is not None and upscaled_alpha.size != expected_size:
            raise RuntimeError(f'{self.model.label} returned alpha at {upscaled_alpha.size}, expected {expected_size}')
        return UpscaleResult(upscaled, upscaled_alpha, self.model, self.request.scale, self.device)


def _cuda_gpu_id(request: UpscaleRequest) -> int | None:
    if request.mode is None:
        return request.gpu_id

    import torch

    count = 0 if request.mode == 'cpu' or not torch.cuda.is_available() else torch.cuda.device_count()
    selected = select_gpu_id(request.mode, request.gpu_id, lambda index: index < count, 'CUDA')
    return CPU_DEVICE_ID if selected is None else selected
