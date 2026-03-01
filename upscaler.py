"""
Core ImageUpscaler class for AI-powered upscaling.
"""

from pathlib import Path
from typing import Optional, Tuple

# Try to import AI upscaling dependencies
try:
    import numpy as np
    from PIL import Image
    import torch
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
    DEPENDENCIES_AVAILABLE = True
    MISSING_PACKAGE = ""  # No error
except ImportError as e:
    DEPENDENCIES_AVAILABLE = False
    MISSING_PACKAGE = str(e)
    # Import PIL separately since it's always needed
    from PIL import Image
    import numpy as np


class ImageUpscaler:
    """
    AI-powered image upscaler using Real-ESRGAN.
    
    Real-ESRGAN uses deep learning to intelligently upscale images by predicting
    realistic high-resolution details rather than just making pixels bigger.
    """
    
    def __init__(self, scale: int = 4, model_name: str = 'RealESRGAN_x4plus', gpu_id: Optional[int] = None):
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
        if not DEPENDENCIES_AVAILABLE:
            raise ImportError(
                f"Required dependencies not available!\n"
                f"Error: {MISSING_PACKAGE}\n\n"
                f"Install with: pip install torch torchvision realesrgan basicsr\n"
                f"For GPU support, see: https://pytorch.org/get-started/locally/"
            )
        
        # Validate scale parameter
        if scale not in (2, 4):
            raise ValueError(f"Scale must be 2 or 4, got {scale}")
        
        self.scale = scale
        self.model_name = model_name
        self.gpu_id = gpu_id
        self.upsampler = None
        
        # Determine device (GPU or CPU)
        if gpu_id == -1:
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
        # Model architecture configuration
        if '4plus' in self.model_name:
            # RealESRGAN_x4plus uses a 23-block RRDB network
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            netscale = 4
        elif '2plus' in self.model_name:
            # RealESRGAN_x2plus uses similar architecture but 2x scale
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
            netscale = 2
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Model URLs (these are the official Real-ESRGAN weights)
        model_urls = {
            'RealESRGAN_x4plus': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
            'RealESRNet_x4plus': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth',
            'RealESRGAN_x2plus': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
        }
        
        # Get the model URL
        if self.model_name not in model_urls:
            raise ValueError(f"Unknown model: {self.model_name}. Choose from: {list(model_urls.keys())}")
        
        model_url = model_urls[self.model_name]
        
        # Initialize the Real-ESRGAN upsampler
        # This handles model downloading, caching, and GPU/CPU setup
        self.upsampler = RealESRGANer(
            scale=netscale,
            model_path=str(model_path) if model_path else model_url,
            model=model,
            tile=0,  # 0 = process whole image at once (uses more VRAM but faster)
            tile_pad=10,
            pre_pad=0,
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
        img_np = np.array(img)
        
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
                    "3. Use CPU mode (slower but works): --gpu-id -1"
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
        if self.device.type == 'cuda':
            gpu_name = torch.cuda.get_device_name(self.device.index or 0)
            gpu_memory = torch.cuda.get_device_properties(self.device.index or 0).total_memory / 1e9
            return f"GPU: {gpu_name} ({gpu_memory:.1f}GB VRAM)"
        else:
            return "CPU (this will be slow!)"