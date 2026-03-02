"""
Waifu2x-based image upscaler.

Waifu2x is an image super-resolution model originally designed for anime-style images
but works well on general images too. This implementation uses the waifu2x-python
package which wraps the waifu2x-ncnn-vulkan executable.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

from .constants import (
    SUPPORTED_SCALES,
    WAIFU2X_NOISE_LEVELS,
    ERROR_WAIFU2X_DEPS,
    ERROR_GPU_OOM
)

# Try to import Waifu2x dependencies
try:
    import numpy as np
    from PIL import Image
    from waifu2x_python import Waifu2x, ProcessingConfig, ModelType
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
                   -1 = none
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
            raise ImportError(ERROR_WAIFU2X_DEPS.format(error=WAIFU2X_ERROR))
        
        # Validate scale parameter (waifu2x supports 2x and 4x)
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"Scale must be {' or '.join(map(str, SUPPORTED_SCALES))}, got {scale}")
        
        # Validate noise parameter (waifu2x-python accepts -1 to 3)
        if noise not in WAIFU2X_NOISE_LEVELS:
            raise ValueError(f"Noise must be {'-'.join(map(str, WAIFU2X_NOISE_LEVELS))}, got {noise}")
        
        self.scale = scale
        self.noise = noise
        self.gpu_id = gpu_id
        self.tta_mode = tta_mode
        self.upsampler = None
        
        # Path to waifu2x-ncnn-vulkan executable
        # Look in the package directory first
        self.executable_path = self._find_executable()
    
    def _find_executable(self) -> Optional[Path]:
        """
        Find the waifu2x-ncnn-vulkan executable.
        
        Returns:
            Path to the executable, or None to use default search
        """
        # Check package directory first
        package_dir = Path(__file__).parent
        binary_path = package_dir / "waifu2x_ncnn_vulkan_binaries" / "windows" / "waifu2x-ncnn-vulkan.exe"
        
        if binary_path.exists():
            return binary_path
        
        # Otherwise, let waifu2x-python search default locations
        return None
    
    def load_model(self) -> None:
        """
        Load the Waifu2x model.
        
        On first run, this will download the model files if needed.
        Subsequent runs will use the cached model.
        """
        # Create processing configuration
        config = ProcessingConfig(
            model=ModelType.CUNET,  # High-quality model
            scale=self.scale,
            noise=self.noise,
            gpu_id=self.gpu_id,
            tile_size=0,  # Auto tile size
            num_threads=4  # Number of CPU threads
        )
        
        # Initialize Waifu2x with executable path
        self.upsampler = Waifu2x(
            executable_path=str(self.executable_path) if self.executable_path else None,
            config=config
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
        
        # waifu2x-python works with files, so we need to use temp files
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as input_file:
            input_path = input_file.name
            # Save input image
            img.save(input_path, 'PNG')
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as output_file:
            output_path = output_file.name
        
        try:
            # Process image with Waifu2x
            result = self.upsampler.process(input_path, output_path)
            
            if not result.success:
                # Check for common errors
                error_msg = result.error_message or "Unknown error"
                if "out of memory" in error_msg.lower() or "vkAllocateMemory" in error_msg.lower():
                    raise RuntimeError(
                        ERROR_GPU_OOM.format(
                            width=img.size[0],
                            height=img.size[1],
                            error=error_msg
                        )
                    )
                elif self.gpu_id == -1 and ("3221225477" in error_msg or "failed" in error_msg.lower()):
                    raise RuntimeError(
                        f"Waifu2x CPU mode failed (this is a known issue with waifu2x-ncnn-vulkan on some systems).\n"
                        f"Try using GPU mode instead: gpu_id=0\n"
                        f"Original error: {error_msg}"
                    )
                else:
                    raise RuntimeError(f"Waifu2x processing failed: {error_msg}")
            
            # Load the upscaled image
            upscaled_img = Image.open(output_path)
            upscaled_img.load()  # Ensure image data is loaded before file is deleted
            
        finally:
            # Clean up temp files
            try:
                os.unlink(input_path)
            except Exception:
                pass
            try:
                os.unlink(output_path)
            except Exception:
                pass
        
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
