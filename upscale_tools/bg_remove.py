"""
AI-powered background removal using rembg.

rembg is a tool to remove images background using deep learning models.
It uses U2-Net for accurate subject segmentation and background removal.
"""

import sys
from typing import Tuple
from PIL import Image
from .constants import ERROR_REMBG_DEPS, REMBG_MODELS

_rembg_error = ""
try:
    from rembg import remove as rembg_remove
    from rembg import new_session
except ImportError as e:
    _rembg_error = str(e)
    new_session = None
    rembg_remove = None

REMBG_AVAILABLE = new_session is not None
REMBG_ERROR = _rembg_error


def _preload_cuda_dlls() -> None:
    """Make the environment's CUDA libraries visible before ONNX creates a session."""
    if sys.platform != 'win32':
        return
    try:
        from onnxruntime import get_available_providers, preload_dlls
    except ImportError:
        # Older ONNX Runtime releases do not expose the preload API.
        return
    if 'CUDAExecutionProvider' in get_available_providers():
        preload_dlls()


class BackgroundRemover:
    """
    AI-powered background remover using rembg (U2-Net).
    
    Removes backgrounds from images using deep learning segmentation.
    Returns the subject with a transparent background (alpha channel).
    """
    
    def __init__(
        self,
        model_name: str = 'u2net',
        alpha_matting: bool = False,
        alpha_matting_foreground_threshold: int = 240,
        alpha_matting_background_threshold: int = 10,
        alpha_matting_erode_size: int = 10
    ):
        """
        Initialize the background remover.
        
        Args:
            model_name: Which model to use:
                - 'u2net' - Original U2-Net model (default, best general purpose)
                - 'u2netp' - Lightweight version (faster, less accurate)
                - 'u2net_human_seg' - Optimized for people
                - 'u2net_cloth_seg' - Optimized for clothing
                - 'silueta' - Alternative model
                - 'isnet-general-use' - ISNet model (high quality)
                - 'isnet-anime' - ISNet optimized for anime
            alpha_matting: Enable alpha matting for better edge quality (slower)
            alpha_matting_foreground_threshold: Foreground detection threshold (0-255)
            alpha_matting_background_threshold: Background detection threshold (0-255)
            alpha_matting_erode_size: Erosion size for alpha matting
        
        Raises:
            ImportError: If rembg is not installed
        """
        if not REMBG_AVAILABLE:
            raise ImportError(
                f"Background removal dependencies not available!\n"
                f"Error: {REMBG_ERROR}\n\n"
                f"Install with: pip install rembg[gpu]\n"
                f"Or for CPU: pip install rembg"
            )
        
        # Validate model name
        if model_name not in REMBG_MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Choose from: {REMBG_MODELS}"
            )
        
        self.model_name = model_name
        self.alpha_matting = alpha_matting
        self.alpha_matting_foreground_threshold = alpha_matting_foreground_threshold
        self.alpha_matting_background_threshold = alpha_matting_background_threshold
        self.alpha_matting_erode_size = alpha_matting_erode_size
        self.session = None
    
    def load_model(self) -> None:
        """
        Load the background removal model.
        
        On first run, this will download the model weights (~176MB for u2net).
        Subsequent runs will use the cached model.
        """
        # Create rembg session with selected model
        if new_session is None:
            raise ImportError(ERROR_REMBG_DEPS.format(error=REMBG_ERROR))
        _preload_cuda_dlls()
        self.session = new_session(self.model_name)
    
    def remove_background(
        self,
        img: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Remove background from an image.
        
        Args:
            img: PIL Image to process (RGB or RGBA mode)
        
        Returns:
            Tuple of (image_with_transparent_bg, alpha_mask)
            - image_with_transparent_bg: RGBA image with background removed
            - alpha_mask: The extracted alpha mask (L mode)
        
        Raises:
            RuntimeError: If model hasn't been loaded yet
        """
        if self.session is None:
            raise RuntimeError("Model not loaded! Call load_model() first.")
        if rembg_remove is None:
            raise ImportError(ERROR_REMBG_DEPS.format(error=REMBG_ERROR))
        
        # Convert to RGB if needed (rembg expects RGB)
        if img.mode == 'RGBA':
            # Extract existing alpha but process RGB only
            existing_alpha = img.split()[3]
            img_rgb = img.convert('RGB')
        else:
            existing_alpha = None
            img_rgb = img.convert('RGB')
        
        # Remove background using rembg
        try:
            output_rgba = rembg_remove(
                img_rgb,
                session=self.session,
                alpha_matting=self.alpha_matting,
                alpha_matting_foreground_threshold=self.alpha_matting_foreground_threshold,
                alpha_matting_background_threshold=self.alpha_matting_background_threshold,
                alpha_matting_erode_size=self.alpha_matting_erode_size,
                only_mask=False
            )
        except Exception as e:
            raise RuntimeError(
                f"Background removal failed!\n"
                f"Error: {str(e)}\n\n"
                f"This might be a model loading or processing error."
            ) from e
        
        # Ensure output is a PIL Image (rembg returns PIL Image)
        if not isinstance(output_rgba, Image.Image):
            raise RuntimeError(f"Expected PIL Image, got {type(output_rgba)}")
        
        # Extract the alpha mask
        alpha_mask = output_rgba.split()[3]
        
        # If input had alpha, combine with new mask
        if existing_alpha is not None:
            import numpy as np
            
            # Combine masks: keep minimum (most transparent)
            existing_arr = np.array(existing_alpha)
            new_arr = np.array(alpha_mask)
            combined_arr = np.minimum(existing_arr, new_arr)
            alpha_mask = Image.fromarray(combined_arr, mode='L')
            
            # Update output with combined alpha
            rgb = output_rgba.convert('RGB')
            output_rgba = rgb.copy()
            output_rgba.putalpha(alpha_mask)
        
        return output_rgba, alpha_mask
    
    def get_model_info(self) -> str:
        """
        Get information about the model being used.
        
        Returns:
            String describing the model
        """
        model_descriptions = {
            'u2net': 'U2-Net (general purpose, best quality)',
            'u2netp': 'U2-Net Portable (faster, lightweight)',
            'u2net_human_seg': 'U2-Net Human (optimized for people)',
            'u2net_cloth_seg': 'U2-Net Cloth (optimized for clothing)',
            'silueta': 'Silueta (alternative model)',
            'isnet-general-use': 'ISNet General (high quality)',
            'isnet-anime': 'ISNet Anime (optimized for anime)'
        }
        return model_descriptions.get(self.model_name, self.model_name)


# Convenience function
def remove_background(
    img: Image.Image,
    model_name: str = 'u2net',
    alpha_matting: bool = False
) -> Tuple[Image.Image, Image.Image]:
    """
    One-shot convenience function to remove background from an image.
    
    Args:
        img: PIL Image to process
        model_name: Which model to use (default 'u2net')
        alpha_matting: Enable alpha matting for better edges (slower)
    
    Returns:
        Tuple of (image_with_transparent_bg, alpha_mask)
    
    Example:
        from PIL import Image
        from upscale_tools import remove_background
        
        img = Image.open('input.jpg')
        result, mask = remove_background(img)
        result.save('output.png')
    """
    remover = BackgroundRemover(
        model_name=model_name,
        alpha_matting=alpha_matting
    )
    remover.load_model()
    return remover.remove_background(img)
