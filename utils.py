"""
Utility functions for upscaling.
"""

from typing import Tuple, Optional
from PIL import Image

from .upscaler import ImageUpscaler, DEPENDENCIES_AVAILABLE, MISSING_PACKAGE


def check_dependencies() -> Tuple[bool, str]:
    """
    Check if required dependencies are available.
    
    Returns:
        (dependencies_available, error_message)
    """
    if DEPENDENCIES_AVAILABLE:
        return True, ""
    
    error_msg = (
        "❌ AI upscaling dependencies not installed!\n\n"
        "Required packages: torch, torchvision, realesrgan, basicsr\n\n"
        "Installation options:\n"
        "  • CPU (works everywhere, slow): pip install torch torchvision realesrgan basicsr\n"
        "  • GPU (fast, needs NVIDIA): see https://pytorch.org/get-started/locally/\n\n"
        f"Error details: {MISSING_PACKAGE}"
    )
    return False, error_msg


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
    # Input image: width * height * 3 (RGB) * 4 bytes (float32)
    input_bytes = width * height * 3 * 4
    
    # Output image: (width*scale) * (height*scale) * 3 * 4
    output_bytes = (width * scale) * (height * scale) * 3 * 4
    
    # Neural network intermediate features: ~5-10x input size (rough estimate)
    # Real-ESRGAN has 23 RRDB blocks, each creating feature maps
    intermediate_bytes = input_bytes * 8
    
    total_bytes = input_bytes + output_bytes + intermediate_bytes
    return total_bytes / (1024 ** 3)  # Convert bytes to GiB (binary gigabytes)


def upscale_image(img: Image.Image, scale: int = 4, 
                 alpha: Optional[Image.Image] = None,
                 model_name: str = 'RealESRGAN_x4plus',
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
    upscaler = ImageUpscaler(scale=scale, model_name=model_name, gpu_id=gpu_id)
    upscaler.load_model()
    return upscaler.upscale(img, alpha)