"""
AI-powered image upscaling tools using Real-ESRGAN or Waifu2x.

This module provides intelligent upscaling that predicts realistic high-resolution
details rather than just interpolating pixels. Supports two upscaling engines:

- Real-ESRGAN: General-purpose upscaling (2x, 4x) - best for photographs
- Waifu2x: Anime/illustration upscaling (2x, 4x) - works on photos too

Both models were trained on millions of low-res → high-res image pairs and learned
to predict what realistic high-resolution details should look like.

Usage as library:
    from upscale_tools import ImageUpscaler, Waifu2xUpscaler, load_image, save_image
    
    # Real-ESRGAN (default)
    img, alpha, fmt = load_image('input.png')
    upscaler = ImageUpscaler(scale=4, model_name='RealESRGAN_x4plus', gpu_id=0)
    upscaler.load_model()
    upscaled, upscaled_alpha = upscaler.upscale(img, alpha)
    save_image(upscaled, 'output.png', alpha=upscaled_alpha)
    
    # Waifu2x (alternative)
    upscaler = Waifu2xUpscaler(scale=2, noise=2, gpu_id=0)
    upscaler.load_model()
    upscaled, upscaled_alpha = upscaler.upscale(img, alpha)
    save_image(upscaled, 'output.png', alpha=upscaled_alpha)

Usage as CLI:
    # Real-ESRGAN
    python -m upscale_tools input.png --scale 4x --output output.png
    
    # Waifu2x
    python -m upscale_tools input.png --upscaler waifu2x --scale 2x --noise 2
"""

__version__ = '1.0.0'
__author__ = 'Hueforge Optimizer Team'

from .upscaler import ImageUpscaler
from .waifu2x_upscaler import Waifu2xUpscaler
from .bg_remove import BackgroundRemover, remove_background
from .image_io import load_image, save_image, get_image_info
from .utils import (
    check_dependencies,
    estimate_memory_usage,
    upscale_image
)

__all__ = [
    'ImageUpscaler',
    'Waifu2xUpscaler',
    'BackgroundRemover',
    'upscale_image',
    'remove_background',
    'load_image',
    'save_image',
    'get_image_info',
    'check_dependencies',
    'estimate_memory_usage',
]