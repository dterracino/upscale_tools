"""
Constants and configuration for upscale_tools.

Centralizes all magic numbers, error messages, and configuration constants
to follow DRY (Don't Repeat Yourself) principle.
"""

from dataclasses import dataclass
from typing import Dict

# =============================================================================
# Memory Estimation Constants
# =============================================================================

# Multiplier for estimating intermediate feature map memory usage
# Real-ESRGAN has 23 RRDB blocks, each creating feature maps
# Empirically, intermediate features use ~8x the input image memory
MEMORY_INTERMEDIATE_MULTIPLIER = 8

# Bytes per pixel for RGB image in float32 format
BYTES_PER_PIXEL_RGB_FP32 = 3 * 4  # 3 channels * 4 bytes (float32)

# Bytes in a binary gigabyte (GiB)
BYTES_PER_GIB = 1024 ** 3


# =============================================================================
# Error Messages (DRY - Don't Repeat Yourself)
# =============================================================================

ERROR_REALESRGAN_DEPS = """❌ AI upscaling dependencies not installed!

Required packages: torch, torchvision, realesrgan, basicsr

Installation options:
  • CPU (works everywhere, slow): pip install torch torchvision realesrgan basicsr
  • GPU (fast, needs NVIDIA): see https://pytorch.org/get-started/locally/

Error details: {error}"""

ERROR_WAIFU2X_DEPS = """❌ Waifu2x dependencies not installed!

Install with: pip install waifu2x-python

Error details: {error}"""

ERROR_GPU_OOM = """GPU out of memory!

Input size: {width}×{height}
Try:
  • Using CPU mode (--gpu-id -1)
  • Using a smaller scale factor
  • Resizing the input image first

Original error: {error}"""


# =============================================================================
# Upscaler Configuration
# =============================================================================

# Supported scale factors for both engines
SUPPORTED_SCALES = (2, 4)

# Noise reduction levels for Waifu2x (-1 to 3)
# -1 = no effect (same as 0)
# 0 = no noise reduction  
# 1-3 = noise reduction levels (1=low, 2=medium, 3=high)
WAIFU2X_NOISE_LEVELS = (-1, 0, 1, 2, 3)
WAIFU2X_NOISE_LABELS = {
    -1: "none",
    0: "none",
    1: "low",
    2: "medium",
    3: "high"
}


# =============================================================================
# Real-ESRGAN Model Configuration
# =============================================================================

DEFAULT_REALESRGAN_MODEL = 'RealESRGAN_x4plus'


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a Real-ESRGAN model."""
    name: str
    url: str
    scale: int
    num_in_ch: int = 3
    num_out_ch: int = 3
    num_feat: int = 64
    num_block: int = 23
    num_grow_ch: int = 32


# Real-ESRGAN model configurations
REALESRGAN_MODELS: Dict[str, ModelConfig] = {
    DEFAULT_REALESRGAN_MODEL: ModelConfig(
        name=DEFAULT_REALESRGAN_MODEL,
        url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        scale=4,
        num_block=23
    ),
    'RealESRNet_x4plus': ModelConfig(
        name='RealESRNet_x4plus',
        url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth',
        scale=4,
        num_block=23
    ),
    'RealESRGAN_x2plus': ModelConfig(
        name='RealESRGAN_x2plus',
        url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
        scale=2,
        num_block=23
    ),
}


# =============================================================================
# File Processing Configuration
# =============================================================================

# Default JPEG quality for output
DEFAULT_JPEG_QUALITY = 95

# Default enhancement strength
DEFAULT_ENHANCE_STRENGTH = 60

# Tile processing settings (0 = process whole image at once)
REALESRGAN_TILE_SIZE = 0
REALESRGAN_TILE_PAD = 10
REALESRGAN_PRE_PAD = 0


# =============================================================================
# Background Removal Configuration
# =============================================================================

# Supported rembg models
REMBG_MODELS = [
    'u2net',              # General purpose, best quality (default)
    'u2netp',             # Lightweight, faster
    'u2net_human_seg',    # Optimized for people
    'u2net_cloth_seg',    # Optimized for clothing
    'silueta',            # Alternative model
    'isnet-general-use',  # ISNet high quality
    'isnet-anime'         # ISNet for anime
]

# Default background removal model
DEFAULT_BG_MODEL = 'u2net'

# Alpha matting settings
DEFAULT_ALPHA_MATTING = False
DEFAULT_ALPHA_MATTING_FG_THRESHOLD = 240
DEFAULT_ALPHA_MATTING_BG_THRESHOLD = 10
DEFAULT_ALPHA_MATTING_ERODE_SIZE = 10

ERROR_REMBG_DEPS = """❌ Background removal dependencies not installed!

Install with:
  • GPU (recommended): pip install rembg[gpu]
  • CPU (works everywhere): pip install rembg

Error details: {error}"""
