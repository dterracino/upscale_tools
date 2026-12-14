"""
Core ImageUpscaler class for AI-powered upscaling.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from .device_selection import CPU_DEVICE_ID
from .constants import (
    DEFAULT_REALESRGAN_MODEL,
    SUPPORTED_SCALES,
    REALESRGAN_MODELS,
    REALESRGAN_TILE_SIZE,
    REALESRGAN_TILE_PAD,
    REALESRGAN_PRE_PAD,
    ERROR_REALESRGAN_DEPS
)

_missing_package = ""
try:
    import torch
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
except ImportError as e:
    _missing_package = str(e)
    torch = None
    RealESRGANer = None
    RRDBNet = None

DEPENDENCIES_AVAILABLE = RealESRGANer is not None
MISSING_PACKAGE = _missing_package


class ImageUpscaler:
    """
    AI-powered image upscaler using Real-ESRGAN.
    
    Real-ESRGAN uses deep learning to intelligently upscale images by predicting
    realistic high-resolution details rather than just making pixels bigger.
    """
    
    def __init__(self, scale: int = 4, model_name: str = DEFAULT_REALESRGAN_MODEL, gpu_id: Optional[int] = None) -> None:
        """
        Initialize the upscaler.
        
        Args:
            scale: Upscaling factor (2 or 4, default 4)
            model_name: Which Real-ESRGAN model to use:
                - 'RealESRGAN_x4plus': Best general-purpose model (default)
                - 'RealESRNet_x4plus': Sharper but can over-sharpen
                - 'RealESRGAN_x2plus': 2x upscale for subtle enhancement
            gpu_id: GPU device ID (None = auto-detect, -1 = force CPU)
        """
        if not DEPENDENCIES_AVAILABLE or torch is None:
            raise ImportError(ERROR_REALESRGAN_DEPS.format(error=MISSING_PACKAGE))
        
        # Validate scale parameter
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"Scale must be {' or '.join(map(str, SUPPORTED_SCALES))}, got {scale}")
        
        self.scale = scale
        self.model_name = model_name
        self.gpu_id = gpu_id
        self.upsampler = None
        
        # Determine device (GPU or CPU)
        if gpu_id == CPU_DEVICE_ID:
            self.device = torch.device('cpu')
        elif gpu_id is not None:
            self.device = torch.device(f'cuda:{gpu_id}')
        else:
            # Auto-detect: use GPU if available
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self, model_path: Optional[Path] = None) -> None:
        """
        Load the Real-ESRGAN model.
        
        On first run, this will download the model weights (~64MB for x4plus).
        Subsequent runs will use the cached model.
        
        Args:
            model_path: Optional custom path to model weights. If None, uses default
                       cached location (~/.cache/realesrgan or similar)
        """
        # Get model configuration
        if self.model_name not in REALESRGAN_MODELS:
            raise ValueError(
                f"Unknown model: {self.model_name}. "
                f"Choose from: {list(REALESRGAN_MODELS.keys())}"
            )
        
        config = REALESRGAN_MODELS[self.model_name]
        if RRDBNet is None or RealESRGANer is None:
            raise ImportError(ERROR_REALESRGAN_DEPS.format(error=MISSING_PACKAGE))
        
        # Build the RRDB network with configuration from constants
        model = RRDBNet(
            num_in_ch=config.num_in_ch,
            num_out_ch=config.num_out_ch,
            num_feat=config.num_feat,
            num_block=config.num_block,
            num_grow_ch=config.num_grow_ch,
            scale=config.scale
        )
        
        # Initialize the Real-ESRGAN upsampler
        # This handles model downloading, caching, and GPU/CPU setup
        self.upsampler = RealESRGANer(
            scale=config.scale,
            model_path=str(model_path) if model_path else config.url,
            model=model,
            tile=REALESRGAN_TILE_SIZE,
            tile_pad=REALESRGAN_TILE_PAD,
            pre_pad=REALESRGAN_PRE_PAD,
            half=False,  # Use FP32 (more accurate, slightly slower)
            device=self.device
        )
    
    def upscale(self, img: Image.Image, alpha: Optional[Image.Image] = None) -> Tuple[Image.Image, Optional[Image.Image]]:
        """
        Upscale an image using AI.
        
        The magic happens here! Real-ESRGAN looks at the low-res image and predicts
        what realistic high-resolution details should exist. It doesn't just make
        pixels bigger - it hallucinates NEW detail based on patterns it learned
        from training on millions of images!
        
        Args:
            img: PIL Image to upscale (RGB mode)
            alpha: Optional alpha channel to upscale separately
        
        Returns:
            Tuple of (upscaled_image, upscaled_alpha)
        """
        if self.upsampler is None:
            raise RuntimeError("Model not loaded! Call load_model() first.")
        
        # Convert PIL Image to numpy array (Real-ESRGAN expects this format)
        img_np = np.array(img, dtype=np.uint8)
        
        # Ensure RGB format (Real-ESRGAN expects channels in BGR order like OpenCV)
        # But PIL gives us RGB, so we convert
        img_bgr = img_np[:, :, ::-1]  # RGB → BGR
        
        # THE MAGIC HAPPENS HERE! 🎨✨
        # Real-ESRGAN's neural network analyzes the image and predicts high-res details
        try:
            # enhance() returns (output, _) where output is the upscaled BGR image
            output_bgr, _ = self.upsampler.enhance(img_bgr, outscale=self.scale)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                raise RuntimeError(
                    "GPU out of memory! Try one of these:\n"
                    "1. Use a smaller upscale (--scale 2x instead of 4x)\n"
                    "2. Resize the image first\n"
                    "3. Use CPU mode (slower but works): --mode cpu"
                ) from e
            raise
        
        # Convert back to RGB and then to PIL Image
        output_rgb = output_bgr[:, :, ::-1]  # BGR → RGB
        upscaled_img = Image.fromarray(output_rgb)
        
        # Upscale alpha channel if provided
        # We use simple Lanczos interpolation for alpha since it represents transparency,
        # not image detail. AI upscaling is unnecessary and could introduce artifacts.
        # The alpha channel will remain separate and can be recombined when saving.
        upscaled_alpha = None
        if alpha is not None:
            new_size = upscaled_img.size
            upscaled_alpha = alpha.resize(new_size, Image.Resampling.LANCZOS)
        
        return upscaled_img, upscaled_alpha
    
    def get_device_info(self) -> str:
        """Get information about the device being used (GPU or CPU)."""
        if self.device.type == 'cuda' and torch is not None:
            index = self.device.index or 0
            gpu_name = torch.cuda.get_device_name(index)
            _, total_bytes = torch.cuda.mem_get_info(index)
            gpu_memory = total_bytes / 1e9
            return f"GPU: {gpu_name} ({gpu_memory:.1f}GB VRAM)"
        else:
            return "CPU (this will be slow!)"
