"""
Utility functions for upscaling.
"""

from typing import Tuple, Optional
from PIL import Image

from .constants import (
    DEFAULT_REALESRGAN_MODEL,
    ERROR_REALESRGAN_DEPS,
    MEMORY_INTERMEDIATE_MULTIPLIER,
    BYTES_PER_PIXEL_RGB_FP32,
    BYTES_PER_GIB
)
from .upscale_session import UpscaleRequest, UpscaleSession


def check_dependencies() -> Tuple[bool, str]:
    """
    Check if required dependencies are available.
    
    Returns:
        (dependencies_available, error_message)
    """
    from .upscaler import DEPENDENCIES_AVAILABLE, MISSING_PACKAGE

    if DEPENDENCIES_AVAILABLE:
        return True, ""
    
    return False, ERROR_REALESRGAN_DEPS.format(error=MISSING_PACKAGE)


def estimate_memory_usage(width: int, height: int, scale: int) -> float:
    """
    Estimate VRAM/RAM needed for upscaling.
    
    Real-ESRGAN needs to hold:
    - Input image in memory
    - Intermediate feature maps (the neural network layers)
    - Output image in memory
    
    This is a rough estimate!
    
    Args:
        width: Input image width in pixels
        height: Input image height in pixels
        scale: Upscaling factor (2 or 4)
    
    Returns:
        Estimated memory in GB (GiB - binary gigabytes)
    """
    # Input image: width * height * BYTES_PER_PIXEL_RGB_FP32
    input_bytes = width * height * BYTES_PER_PIXEL_RGB_FP32
    
    # Output image: (width*scale) * (height*scale) * BYTES_PER_PIXEL_RGB_FP32
    output_bytes = (width * scale) * (height * scale) * BYTES_PER_PIXEL_RGB_FP32
    
    # Neural network intermediate features
    # Real-ESRGAN has 23 RRDB blocks, each creating feature maps
    intermediate_bytes = input_bytes * MEMORY_INTERMEDIATE_MULTIPLIER
    
    total_bytes = input_bytes + output_bytes + intermediate_bytes
    return total_bytes / BYTES_PER_GIB  # Convert bytes to GiB (binary gigabytes)


def upscale_image(img: Image.Image, scale: int = 4, 
                 alpha: Optional[Image.Image] = None,
                 model_name: str = DEFAULT_REALESRGAN_MODEL,
                 gpu_id: Optional[int] = None) -> Tuple[Image.Image, Optional[Image.Image]]:
    """
    One-shot convenience function to upscale an image.
    
    This is the simplest way to upscale - just pass in an image and get back
    the upscaled version. For more control, use ImageUpscaler class directly.
    
    Args:
        img: PIL Image to upscale (RGB mode)
        scale: Upscaling factor (2 or 4, default 4)
        alpha: Optional alpha channel to upscale
        model_name: Which model to use (default 'RealESRGAN_x4plus')
        gpu_id: GPU device ID (-1 for CPU, None for auto-detect)
    
    Returns:
        Tuple of (upscaled_image, upscaled_alpha)
    
    Example:
        from PIL import Image
        from upscale_tools import upscale_image
        
        img = Image.open('input.jpg')
        upscaled, _ = upscale_image(img, scale=4)
        upscaled.save('output.png')
    """
    session = UpscaleSession(UpscaleRequest(scale=scale, model_id=model_name, gpu_id=gpu_id))
    result = session.upscale(img, alpha)
    return result.image, result.alpha
