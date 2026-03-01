"""
Waifu2x-based image upscaler.

Waifu2x is an image super-resolution model originally designed for anime-style images
but works well on general images too. This implementation uses the waifu2x-python
package which provides a simple Python interface.
"""

from pathlib import Path
from typing import Optional, Tuple

# Try to import Waifu2x dependencies
try:
    import numpy as np
    from PIL import Image
    from waifu2x import Waifu2x as Waifu2xProcessor
    WAIFU2X_AVAILABLE = True
    WAIFU2X_ERROR = ""
except ImportError as e:
    WAIFU2X_AVAILABLE = False
    WAIFU2X_ERROR = str(e)
    # Import PIL separately since it's always needed
    from PIL import Image
    import numpy as np


class Waifu2xUpscaler:
    """
    Image upscaler using Waifu2x.
    
    Waifu2x was originally designed for anime/illustration upscaling but works
    on photographs too. It tends to produce sharper results than Real-ESRGAN
    but may over-sharpen in some cases.
    """
    
    def __init__(
        self, 
        scale: int = 2, 
        noise: int = 0,
        gpu_id: int = 0,
        tta_mode: bool = False
    ):
        """
        Initialize the Waifu2x upscaler.
        
        Args:
            scale: Upscaling factor (2 or 4, default 2)
            noise: Noise reduction level:
                   0 = none (default)
                   1 = low  
                   2 = medium
                   3 = high (most aggressive)
            gpu_id: GPU device ID to use (0, 1, 2, etc.)
                   Use -1 for CPU (slower but works everywhere)
            tta_mode: Test-Time Augmentation mode (slower but higher quality)
                     Processes image 8 times with flips/rotations and averages
        
        Raises:
            ImportError: If waifu2x-python is not installed
            ValueError: If scale is invalid
        """
        if not WAIFU2X_AVAILABLE:
            raise ImportError(
                f"Waifu2x dependencies not available!\n"
                f"Error: {WAIFU2X_ERROR}\n\n"
                f"Install with: pip install waifu2x-python"
            )
        
        # Validate scale parameter (waifu2x-python supports 2x and 4x)
        if scale not in (2, 4):
            raise ValueError(f"Scale must be 2 or 4, got {scale}")
        
        # Validate noise parameter
        if noise not in (0, 1, 2, 3):
            raise ValueError(f"Noise must be 0-3, got {noise}")
        
        self.scale = scale
        self.noise = noise
        self.gpu_id = gpu_id
        self.tta_mode = tta_mode
        self.upsampler = None
    
    def load_model(self) -> None:
        """
        Load the Waifu2x model.
        
        On first run, this will download the model files if needed.
        Subsequent runs will use the cached model.
        """
        # Initialize Waifu2x processor
        # The waifu2x-python package handles GPU/CPU selection automatically
        use_gpu = (self.gpu_id >= 0)
        self.upsampler = Waifu2xProcessor(
            scale=self.scale,
            noise_level=self.noise,
            use_gpu=use_gpu,
            tta=self.tta_mode
        )
    
    def upscale(
        self, 
        img: Image.Image, 
        alpha_channel: Optional[Image.Image] = None
    ) -> Tuple[Image.Image, Optional[Image.Image]]:
        """
        Upscale an image using Waifu2x.
        
        Args:
            img: PIL Image in RGB mode to upscale
            alpha_channel: Optional alpha channel (will be upscaled using Lanczos)
        
        Returns:
            Tuple of (upscaled_image, upscaled_alpha_channel)
        
        Raises:
            RuntimeError: If model hasn't been loaded yet
        """
        if self.upsampler is None:
            raise RuntimeError("Model not loaded! Call load_model() first.")
        
        # Process image with Waifu2x
        # waifu2x-python accepts and returns PIL Images directly
        try:
            upscaled_img = self.upsampler.upscale(img)
        except Exception as e:
            # Provide helpful error messages for common issues
            error_msg = str(e)
            if "out of memory" in error_msg.lower() or "cuda" in error_msg.lower():
                raise RuntimeError(
                    f"GPU out of memory!\n\n"
                    f"Input size: {img.size[0]}×{img.size[1]}\n"
                    f"Try:\n"
                    f"  • Using CPU mode (--gpu-id -1)\n"
                    f"  • Using a smaller scale factor\n"
                    f"  • Resizing the input image first\n\n"
                    f"Original error: {error_msg}"
                )
            else:
                # Re-raise other errors
                raise
        
        # Handle alpha channel if present
        upscaled_alpha = None
        if alpha_channel is not None:
            # Upscale alpha using high-quality Lanczos interpolation
            new_size = (
                alpha_channel.width * self.scale,
                alpha_channel.height * self.scale
            )
            upscaled_alpha = alpha_channel.resize(new_size, Image.Resampling.LANCZOS)
        
        return upscaled_img, upscaled_alpha
    
    def get_device_info(self) -> str:
        """
        Get information about the device being used.
        
        Returns:
            String describing the device (e.g., "GPU 0" or "CPU")
        """
        if self.gpu_id == -1:
            return "CPU"
        else:
            return f"GPU {self.gpu_id}"
