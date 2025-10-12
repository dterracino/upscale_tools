"""
Image loading and saving utilities with transparency handling.
"""

from typing import Tuple, Optional
from pathlib import Path
from PIL import Image


def load_image(filepath: str | Path) -> Tuple[Image.Image, Optional[Image.Image], Optional[str]]:
    """
    Load an image and handle transparency properly.
    
    Transparency is critical for many use cases - transparent pixels should be
    preserved throughout processing. This function extracts the alpha channel
    separately and returns it alongside the RGB image.
    
    Args:
        filepath: Path to the image file
        
    Returns:
        Tuple of (rgb_image, alpha_channel, original_format)
        - rgb_image: PIL Image in RGB mode
        - alpha_channel: PIL Image of alpha channel, or None if no transparency
        - original_format: Original image format (e.g., 'PNG', 'JPEG', 'WEBP')
    
    Raises:
        FileNotFoundError: If the file doesn't exist
        IOError: If the file can't be opened as an image
    
    Example:
        img, alpha, fmt = load_image('input.png')
        # Process img...
        # Later restore alpha when saving
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Image file not found: {filepath}")
    
    try:
        img = Image.open(filepath)
    except Exception as e:
        raise IOError(f"Failed to open image: {e}") from e
    
    original_format = img.format
    alpha_channel = None
    
    # Check for and preserve alpha channel
    if img.mode in ('RGBA', 'LA', 'PA'):
        # Extract alpha channel before converting to RGB
        alpha_channel = img.getchannel('A')
        img = img.convert('RGB')
    elif 'transparency' in img.info:
        # Handle palette-based transparency
        img = img.convert('RGBA')
        alpha_channel = img.getchannel('A')
        img = img.convert('RGB')
    else:
        # No transparency - just convert to RGB
        img = img.convert('RGB')
    
    return img, alpha_channel, original_format


def save_image(
    img: Image.Image,
    filepath: str | Path,
    alpha: Optional[Image.Image] = None,
    format: Optional[str] = None,
    quality: int = 95
) -> None:
    """
    Save an image with proper format handling.
    
    Handles different image formats appropriately:
    - PNG: Lossless, supports transparency
    - JPEG: Lossy compression, no transparency (strips alpha)
    - WebP: Can be lossless or lossy, supports transparency
    
    Args:
        img: PIL Image to save (RGB or RGBA mode)
        filepath: Output file path
        alpha: Optional alpha channel to restore before saving
        format: Image format ('PNG', 'JPEG', 'WEBP', or None to infer from extension)
        quality: JPEG quality (0-100, default 95)
    
    Example:
        # Save with alpha channel
        save_image(upscaled_img, 'output.png', alpha=upscaled_alpha)
        
        # Save as JPEG (alpha will be stripped)
        save_image(upscaled_img, 'output.jpg', format='JPEG', quality=90)
    """
    filepath = Path(filepath)
    
    # Restore alpha channel if provided
    if alpha is not None:
        # Ensure alpha matches image dimensions
        if alpha.size != img.size:
            alpha = alpha.resize(img.size, Image.Resampling.LANCZOS)
        img = img.copy()  # Don't modify original
        img.putalpha(alpha)
    
    # Determine format
    if format:
        save_format = format.upper()
        if save_format == 'JPG':
            save_format = 'JPEG'
    else:
        # Infer from extension
        ext = filepath.suffix.lower()
        if ext in ('.jpg', '.jpeg'):
            save_format = 'JPEG'
        elif ext == '.webp':
            save_format = 'WEBP'
        elif ext == '.png':
            save_format = 'PNG'
        else:
            # Default to PNG for unknown extensions
            save_format = 'PNG'
    
    # Save with format-specific options
    try:
        if save_format == 'WEBP':
            img.save(filepath, 'WEBP', lossless=True, quality=100)
        elif save_format == 'JPEG':
            # JPEG doesn't support transparency
            if img.mode == 'RGBA':
                # Create white background for transparent areas
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(filepath, 'JPEG', quality=quality, optimize=True)
        else:
            # PNG or other formats
            img.save(filepath, save_format)
    except Exception as e:
        raise IOError(f"Failed to save image to {filepath}: {e}") from e


def get_image_info(filepath: str | Path) -> dict:
    """
    Get basic information about an image file without fully loading it.
    
    Args:
        filepath: Path to the image file
        
    Returns:
        Dictionary with keys: 'width', 'height', 'format', 'mode', 'has_transparency'
    
    Example:
        info = get_image_info('input.png')
        print(f"Size: {info['width']}x{info['height']}")
        print(f"Has transparency: {info['has_transparency']}")
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Image file not found: {filepath}")
    
    try:
        with Image.open(filepath) as img:
            has_transparency = (
                img.mode in ('RGBA', 'LA', 'PA') or
                'transparency' in img.info
            )
            
            return {
                'width': img.width,
                'height': img.height,
                'format': img.format,
                'mode': img.mode,
                'has_transparency': has_transparency
            }
    except Exception as e:
        raise IOError(f"Failed to read image info: {e}") from e