"""Run registered Spandrel models on CPU or CUDA with bounded inference tiles."""

import numpy as np
import torch
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader

from .device_selection import CPU_DEVICE_ID
from .model_registry import ModelSpec, SPANDREL_TILE_CONTEXT, SPANDREL_TILE_SIZE


class SpandrelUpscaler:
    """Own a single RGB checkpoint and preserve alpha separately from inference."""

    def __init__(self, spec: ModelSpec, gpu_id: int | None) -> None:
        if spec.checkpoint is None:
            raise ValueError(f'No checkpoint registered for {spec.model_id}')
        self.spec = spec
        self._checkpoint = spec.checkpoint
        if gpu_id is None:
            gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else CPU_DEVICE_ID
        self._device = torch.device('cpu' if gpu_id == CPU_DEVICE_ID else f'cuda:{gpu_id}')
        self._model: ImageModelDescriptor | None = None

    def load_model(self) -> None:
        descriptor = ModelLoader().load_from_file(self._checkpoint.cached_path())
        if not isinstance(descriptor, ImageModelDescriptor):
            raise ValueError(f'{self.spec.label} must accept an image without a mask')
        if (descriptor.input_channels, descriptor.output_channels, descriptor.scale) != (3, 3, self.spec.native_scale):
            raise ValueError(f'{self.spec.label} must support RGB at native {self.spec.native_scale}x')
        self._model = descriptor.to(device=self._device, dtype=torch.float32).eval()

    def get_device_info(self) -> str:
        if self._device.type == 'cuda':
            return f'GPU: {torch.cuda.get_device_name(self._device)} ({self._device})'
        return 'CPU'

    def upscale(self, img: Image.Image, alpha: Image.Image | None = None) -> tuple[Image.Image, Image.Image | None]:
        model = self._model
        if model is None:
            raise RuntimeError('Model not loaded! Call load_model() first.')

        scale = self.spec.native_scale
        width, height = img.size
        result = Image.new('RGB', (width * scale, height * scale))
        source = img.convert('RGB')
        size = SPANDREL_TILE_SIZE
        context = SPANDREL_TILE_CONTEXT
        with torch.inference_mode():
            for y in range(0, height, size):
                for x in range(0, width, size):
                    right, bottom = min(x + size, width), min(y + size, height)
                    left_ctx, top_ctx = max(x - context, 0), max(y - context, 0)
                    box = (left_ctx, top_ctx, min(right + context, width), min(bottom + context, height))
                    tile = self._infer_tile(model, source.crop(box))
                    # Keep each core once. Context lets the model see beyond interior tile boundaries.
                    core = tile.crop((
                        (x - left_ctx) * scale, (y - top_ctx) * scale,
                        (right - left_ctx) * scale, (bottom - top_ctx) * scale,
                    ))
                    result.paste(core, (x * scale, y * scale))
        return result, alpha.resize(result.size, Image.Resampling.LANCZOS) if alpha is not None else None

    def _infer_tile(self, model: ImageModelDescriptor, tile: Image.Image) -> Image.Image:
        pixels = torch.as_tensor(np.asarray(tile, dtype=np.uint8).copy(), device=self._device, dtype=torch.float32)
        tensor = pixels.permute(2, 0, 1).unsqueeze(0).div_(255)
        output = model(tensor)[0].permute(1, 2, 0)
        expected_shape = (tile.height * self.spec.native_scale, tile.width * self.spec.native_scale, 3)
        if tuple(output.shape) != expected_shape:
            raise RuntimeError(f'{self.spec.label} returned tile shape {tuple(output.shape)}, expected {expected_shape}')
        rgb = output.clamp(0, 1).mul_(255).round_().to(device='cpu', dtype=torch.uint8)
        return Image.fromarray(np.asarray(rgb, dtype=np.uint8))
