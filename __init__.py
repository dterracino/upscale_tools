"""
AI-powered image upscaling tools using Real-ESRGAN.

This module provides intelligent upscaling that predicts realistic high-resolution
details rather than just interpolating pixels. Real-ESRGAN was trained on millions
of low-res → high-res image pairs and learned to predict what realistic 
high-resolution details should look like.

Usage as library:
    from upscale_tools import ImageUpscaler, upscale_image, load_image, save_image
    
    # Simple one-shot upscaling
    img, alpha, fmt = load_image('input.png')
    upscaled, upscaled_alpha = upscale_image(img, scale=4, alpha=alpha)
    save_image(upscaled, 'output.png', alpha=upscaled_alpha)
    
    # Advanced usage with custom settings
    upscaler = ImageUpscaler(scale=4, model_name='RealESRGAN_x4plus', gpu_id=0)
    upscaler.load_model()
    upscaled, alpha = upscaler.upscale(img, alpha_channel)

Usage as CLI:
    python -m upscale_tools input.png --scale 4x --output output.png
"""

__version__ = '1.0.0'
__author__ = 'Hueforge Optimizer Team'

from .upscaler import ImageUpscaler
from .image_io import load_image, save_image, get_image_info
from .utils import (
    check_dependencies,
    estimate_memory_usage,
    upscale_image
)

__all__ = [
    'ImageUpscaler',
    'upscale_image',
    'load_image',
    'save_image',
    'get_image_info',
    'check_dependencies',
    'estimate_memory_usage',
]