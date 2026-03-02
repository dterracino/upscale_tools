"""
Command-line interface for upscale_tools.

This is a THIN CLI layer - it only handles argument parsing and calls
the core functions. All actual logic lives in other modules.
"""

import argparse
import sys
from pathlib import Path
from typing import Tuple

from PIL import Image

from .upscaler import ImageUpscaler
from .waifu2x_upscaler import Waifu2xUpscaler, WAIFU2X_AVAILABLE
from .bg_remove import BackgroundRemover, REMBG_AVAILABLE
from .image_io import load_image, save_image, get_image_info
from .utils import check_dependencies, estimate_memory_usage
from .stopwatch import Stopwatch
from .constants import (
    WAIFU2X_NOISE_LABELS,
    ERROR_WAIFU2X_DEPS,
    SUPPORTED_SCALES,
    DEFAULT_JPEG_QUALITY,
    REMBG_MODELS,
    DEFAULT_BG_MODEL,
    ERROR_REMBG_DEPS
)

def format_file_size(bytes_size: int) -> str:
    """Format file size in human-readable format."""
    size = float(bytes_size)  # Convert to float for division
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='AI-powered image upscaling and background removal using Real-ESRGAN, Waifu2x, or rembg',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Real-ESRGAN (default)
  %(prog)s image.jpg --scale 4x
  %(prog)s image.png --scale 2x --output upscaled.png
  %(prog)s image.jpg --scale 4x --model RealESRNet_x4plus --gpu-id 0
  
  # Waifu2x (with noise reduction)
  %(prog)s image.jpg --upscaler waifu2x --scale 2x
  %(prog)s anime.png --upscaler waifu2x --scale 4x --noise 2
  %(prog)s image.png --upscaler waifu2x --scale 2x --tta --gpu-id 0
  
  # Background removal
  %(prog)s image.jpg --remove-bg
  %(prog)s portrait.png --remove-bg --bg-model u2net_human_seg
  %(prog)s image.jpg --remove-bg --alpha-matting
  
  # Upscale and remove background
  %(prog)s image.jpg --scale 4x --remove-bg
        """
    )
    
    # Required arguments
    parser.add_argument('input', 
                       help='Input image file path')
    
    # Upscaler selection
    parser.add_argument('--upscaler',
                       choices=['realesrgan', 'waifu2x'],
                       default='realesrgan',
                       help='Which upscaling engine to use (default: realesrgan)')
    
    # Quality enhancement options
    parser.add_argument('--enhance', action='store_true', 
                       help='Enable quality enhancement (sharpen + local contrast + back-projection)')
    parser.add_argument('--enhance-strength', type=int, default=60, 
                       help='Quality enhancement strength (0-100, default 60)')
    parser.add_argument('--no-backproj', dest='backproj', action='store_false', 
                       help='Disable back-projection refinement')
    parser.set_defaults(backproj=True)

    # Upscaling options
    parser.add_argument('--scale', 
                       choices=['2x', '4x'], 
                       default=None,
                       help='Upscaling factor (optional if only removing background). Both engines support 2x and 4x')
    
    # Real-ESRGAN specific options
    parser.add_argument('--model', 
                       choices=['RealESRGAN_x4plus', 'RealESRNet_x4plus', 'RealESRGAN_x2plus'],
                       default='RealESRGAN_x4plus',
                       help='[Real-ESRGAN] Which model to use (default: RealESRGAN_x4plus)')
    
    # Waifu2x specific options
    parser.add_argument('--noise',
                       type=int,
                       choices=[0, 1, 2, 3],
                       default=0,
                       help='[Waifu2x] Noise reduction level: 0=none, 1=low, 2=med, 3=high (default: 0)')
    
    parser.add_argument('--tta',
                       action='store_true',
                       help='[Waifu2x] Enable Test-Time Augmentation (8x slower, higher quality)')
    
    # Background removal options
    parser.add_argument('--remove-bg',
                       action='store_true',
                       help='Remove background using AI (rembg)')
    
    parser.add_argument('--bg-model',
                       choices=REMBG_MODELS,
                       default=DEFAULT_BG_MODEL,
                       help=f'[Background Removal] Model to use (default: {DEFAULT_BG_MODEL})')
    
    parser.add_argument('--alpha-matting',
                       action='store_true',
                       help='[Background Removal] Enable alpha matting for better edges (slower)')
    
    # GPU options
    parser.add_argument('--gpu-id', 
                       type=int,
                       metavar='ID',
                       help='GPU device ID to use (-1 for CPU, omit for auto-detect)')
    
    # Output options
    parser.add_argument('--output', '-o',
                       metavar='PATH',
                       help='Output file path (default: adds "_upscaled" suffix)')
    
    parser.add_argument('--format',
                       choices=['png', 'jpg', 'webp'],
                       help='Output format (default: same as input)')
    
    parser.add_argument('--jpeg-quality',
                       type=int,
                       default=DEFAULT_JPEG_QUALITY,
                       metavar='Q',
                       help=f'JPEG quality 0-100 (default: {DEFAULT_JPEG_QUALITY})')
    
    return parser.parse_args()


# =============================================================================#
# Helper Functions (Separation of Concerns)
# =============================================================================#

def validate_dependencies(upscaler: str, remove_bg: bool = False) -> None:
    """
    Validate that dependencies for the selected operations are available.
    
    Args:
        upscaler: Which upscaler is being used ('realesrgan' or 'waifu2x')
        remove_bg: Whether background removal is requested
        
    Raises:
        SystemExit: If dependencies are missing
    """
    if upscaler == 'realesrgan':
        deps_ok, error_msg = check_dependencies()
        if not deps_ok:
            print(error_msg, file=sys.stderr)
            sys.exit(1)
    elif upscaler == 'waifu2x':
        if not WAIFU2X_AVAILABLE:
            from .waifu2x_upscaler import WAIFU2X_ERROR
            print(ERROR_WAIFU2X_DEPS.format(error=WAIFU2X_ERROR), file=sys.stderr)
            sys.exit(1)
    
    if remove_bg:
        if not REMBG_AVAILABLE:
            from .bg_remove import REMBG_ERROR
            print(ERROR_REMBG_DEPS.format(error=REMBG_ERROR), file=sys.stderr)
            sys.exit(1)


def validate_scale(upscaler: str, scale_factor: int) -> None:
    """
    Validate that the scale factor is supported by the upscaler.
    
    Args:
        upscaler: Which upscaler is being used
        scale_factor: The scaling factor (e.g., 2, 4)
        
    Raises:
        SystemExit: If scale is not supported
    """
    if scale_factor not in SUPPORTED_SCALES:
        engine_name = "Real-ESRGAN" if upscaler == 'realesrgan' else "Waifu2x"
        supported = ' and '.join(f"{s}x" for s in SUPPORTED_SCALES)
        print(
            f"❌ Error: {engine_name} only supports {supported} scaling, "
            f"got {scale_factor}x",
            file=sys.stderr
        )
        sys.exit(1)


def validate_input_file(input_path: Path) -> int:
    """
    Validate that the input file exists and get its size.
    
    Args:
        input_path: Path to the input file
        
    Returns:
        File size in bytes
        
    Raises:
        SystemExit: If file doesn't exist
    """
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)
    
    return input_path.stat().st_size


def determine_output_path(input_path: Path, output_arg: str | None, remove_bg: bool = False, has_scale: bool = True) -> Path:
    """
    Determine the output file path.
    
    Args:
        input_path: Input file path
        output_arg: User-specified output path (or None for default)
        remove_bg: Whether background removal is being performed
        has_scale: Whether upscaling is being performed
        
    Returns:
        Output file path
    """
    if output_arg:
        return Path(output_arg)
    else:
        # Default: add suffix based on operations
        if remove_bg and has_scale:
            suffix = "_upscaled_nobg"
        elif remove_bg:
            suffix = "_nobg"
        else:
            suffix = "_upscaled"
        
        # Force PNG for background removal (needs alpha channel)
        if remove_bg and input_path.suffix.lower() in ('.jpg', '.jpeg'):
            return input_path.parent / f"{input_path.stem}{suffix}.png"
        else:
            return input_path.parent / f"{input_path.stem}{suffix}{input_path.suffix}"


def print_header(upscaler: str, args) -> None:
    """
    Print processing header with configuration details.
    
    Args:
        upscaler: Which upscaler is being used
        args: Parsed command-line arguments
    """
    input_path = Path(args.input)
    output_path = determine_output_path(input_path, args.output, args.remove_bg, args.scale is not None)
    
    operations = []
    if args.scale:
        engine_name = "Real-ESRGAN" if upscaler == 'realesrgan' else "Waifu2x"
        operations.append(f"Upscaling ({engine_name})")
    if args.remove_bg:
        operations.append("Background Removal")
    
    title = "AI Image " + " + ".join(operations)
    
    print(f"{title}")
    print(f"   Input: {input_path}")
    print(f"   Output: {output_path}")
    
    if args.scale:
        print(f"   Scale: {args.scale}")
        
        if upscaler == 'realesrgan':
            print(f"   Model: {args.model}")
        else:
            print(f"   Noise reduction: {WAIFU2X_NOISE_LABELS[args.noise]}")
            if args.tta:
                print(f"   TTA mode: enabled (slower, higher quality)")
    
    if args.remove_bg:
        print(f"   BG Model: {args.bg_model}")
        if args.alpha_matting:
            print(f"   Alpha matting: enabled")


def load_and_validate_image(input_path: Path) -> Tuple[Image.Image, Image.Image | None, str]:
    """
    Load and validate the input image.
    
    Args:
        input_path: Path to the input image
        
    Returns:
        Tuple of (image, alpha_channel, original_format)
        
    Raises:
        SystemExit: If image cannot be loaded
    """
    print(f"\n📂 Loading image...")
    try:
        img, alpha_channel, original_format = load_image(input_path)
        
        if alpha_channel is not None:
            print(f"   ✓ Transparency detected - alpha channel preserved")
        
        original_width, original_height = img.size
        print(f"   ✓ Loaded: {original_width}×{original_height} pixels")
        
        return img, alpha_channel, original_format
        
    except (FileNotFoundError, IOError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


def create_upscaler(upscaler_type: str, scale_factor: int, args):
    """
    Create and initialize the upscaler.
    
    Args:
        upscaler_type: Which upscaler to use ('realesrgan' or 'waifu2x')
        scale_factor: Scaling factor
        args: Parsed command-line arguments
        
    Returns:
        Tuple of (upscaler_instance, model_description)
    """
    if upscaler_type == 'realesrgan':
        upscaler = ImageUpscaler(
            scale=scale_factor,
            model_name=args.model,
            gpu_id=args.gpu_id
        )
        model_desc = args.model
    else:  # waifu2x
        upscaler = Waifu2xUpscaler(
            scale=scale_factor,
            noise=args.noise,
            gpu_id=args.gpu_id if args.gpu_id is not None else 0,
            tta_mode=args.tta
        )
        model_desc = "Waifu2x"
    
    return upscaler, model_desc


def perform_upscaling(
    upscaler,
    model_desc: str,
    img: Image.Image,
    alpha_channel: Image.Image | None,
    sw: Stopwatch
) -> Tuple[Image.Image, Image.Image | None]:
    """
    Perform the upscaling operation.
    
    Args:
        upscaler: The upscaler instance
        model_desc: Model description for display
        img: Input image
        alpha_channel: Optional alpha channel
        sw: Stopwatch for timing
        
    Returns:
        Tuple of (upscaled_image, upscaled_alpha)
        
    Raises:
        SystemExit: If upscaling fails
    """
    try:
        device_info = upscaler.get_device_info()
        print(f"   Device: {device_info}")
        
        print(f"\n⏳ Loading AI model ({model_desc})...")
        upscaler.load_model()
        print(f"   ✓ Model loaded")
        sw.lap("Model load")
        
        print(f"\nRunning neural network upscaling...")
        upscaled_img, upscaled_alpha = upscaler.upscale(img, alpha_channel)
        
        print(f"   ✓ Upscaling complete! ({upscaled_img.size[0]}×{upscaled_img.size[1]})")
        sw.lap("Upscaling")
        
        return upscaled_img, upscaled_alpha
        
    except RuntimeError as e:
        print(f"\n❌ Upscaling failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


def apply_quality_enhancement(
    upscaled_img: Image.Image,
    original_img: Image.Image,
    scale_factor: int,
    args,
    sw: Stopwatch
) -> Image.Image:
    """
    Apply optional quality enhancement post-processing.
    
    Args:
        upscaled_img: Upscaled image
        original_img: Original low-res image
        scale_factor: Scaling factor used
        args: Parsed command-line arguments
        sw: Stopwatch for timing
        
    Returns:
        Enhanced image (or original upscaled_img if enhancement disabled)
    """
    if not args.enhance:
        return upscaled_img
    
    print(f"\n✨ Applying quality enhancement (strength={args.enhance_strength})...")
    
    from .quality_enhance import QualityEnhancer, pil_to_bgr, bgr_to_pil
    qe = QualityEnhancer()
    
    # NOTE: Quality enhancement only processes RGB channels, not alpha.
    # This is correct because:
    # 1. Alpha represents transparency, not image quality/detail
    # 2. Enhancement operations (unsharp, CLAHE, back-projection) are designed
    #    for color/detail enhancement, not transparency
    # 3. The alpha channel was already upscaled using Lanczos interpolation,
    #    which is appropriate for transparency data
    # 4. Processing alpha with these operations could introduce unwanted artifacts
    
    # Convert PIL -> BGR (numpy)
    lr_bgr = pil_to_bgr(original_img)           # Original low-res RGB (no alpha)
    hr_bgr = pil_to_bgr(upscaled_img)          # Upscaled RGB (no alpha)
    
    hr_refined = qe.refine_bgr(
        hr_bgr, lr_bgr, scale_factor,
        enable_quality=True,
        quality_strength=args.enhance_strength,
        enable_backprojection=args.backproj,
        auto_preclean="auto"
    )
    
    # Convert back to PIL
    enhanced_img = bgr_to_pil(hr_refined)
    print(f"   ✓ Quality enhancement complete")
    sw.lap("Quality enhancement")
    
    return enhanced_img


def perform_background_removal(
    img: Image.Image,
    args,
    sw: Stopwatch
) -> Tuple[Image.Image, Image.Image]:
    """
    Perform background removal on an image.
    
    Args:
        img: Input image (RGB)
        args: Parsed command-line arguments
        sw: Stopwatch for timing
        
    Returns:
        Tuple of (image_with_transparent_bg, alpha_mask)
        
    Raises:
        SystemExit: If background removal fails
    """
    if not args.remove_bg:
        return img, None
    
    print(f"\n🎭 Removing background...")
    print(f"   Model: {args.bg_model}")
    if args.alpha_matting:
        print(f"   Alpha matting: enabled (better edges)")
    
    try:
        # Create background remover
        bg_remover = BackgroundRemover(
            model_name=args.bg_model,
            alpha_matting=args.alpha_matting
        )
        
        # Load model
        print(f"   ⏳ Loading background removal model...")
        bg_remover.load_model()
        print(f"   ✓ Model loaded")
        
        # Remove background
        result_rgba, alpha_mask = bg_remover.remove_background(img)
        print(f"   ✓ Background removed")
        sw.lap("Background removal")
        
        # Extract RGB and alpha separately
        result_rgb = result_rgba.convert('RGB')
        return result_rgb, alpha_mask
        
    except RuntimeError as e:
        print(f"\n❌ Background removal failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


def save_and_report(
    upscaled_img: Image.Image,
    upscaled_alpha: Image.Image | None,
    output_path: Path,
    input_file_size: int,
    args
) -> None:
    """
    Save the upscaled image and report results.
    
    Args:
        upscaled_img: The upscaled image
        upscaled_alpha: Optional upscaled alpha channel
        output_path: Where to save the output
        input_file_size: Original file size for comparison
        args: Parsed command-line arguments
        
    Raises:
        SystemExit: If saving fails
    """
    print(f"\n💾 Saving...")
    try:
        # Determine format
        output_format = args.format.upper() if args.format else None
        
        # Save using our image_io function
        save_image(
            upscaled_img,
            output_path,
            alpha=upscaled_alpha,
            format=output_format,
            quality=args.jpeg_quality
        )
        
        # Report what we saved
        if upscaled_alpha is not None:
            print(f"   ✓ Alpha channel restored")
        
        if output_format == 'WEBP' or (not output_format and output_path.suffix.lower() == '.webp'):
            print(f"   ✓ Saved as WebP (lossless)")
        elif output_format == 'JPEG' or (not output_format and output_path.suffix.lower() in ('.jpg', '.jpeg')):
            print(f"   ✓ Saved as JPEG (quality={args.jpeg_quality})")
        else:
            print(f"   ✓ Saved as PNG")
        
        # Get output file size and compare
        output_file_size = output_path.stat().st_size
        size_increase = output_file_size - input_file_size
        size_increase_percent = (size_increase / input_file_size) * 100
        
        print(f"\n📊 File Size Comparison:")
        print(f"   Input:  {format_file_size(input_file_size)}")
        print(f"   Output: {format_file_size(output_file_size)}")
        if size_increase >= 0:
            print(f"   Increase: {format_file_size(size_increase)} (+{size_increase_percent:.1f}%)")
        else:
            print(f"   Decrease: {format_file_size(abs(size_increase))} ({size_increase_percent:.1f}%)")
        
        print(f"\n✨ Success! Upscaled image saved to: {output_path}")
        
    except IOError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


# =============================================================================#
# Main Entry Point
# =============================================================================#

def main():
    """CLI entry point for upscale_tools."""
    args = parse_args()
    
    # Parse scale factor (if scaling requested)
    scale_factor = int(args.scale.replace('x', '')) if args.scale else None
    
    # Validation steps (fail fast)
    if scale_factor:
        validate_dependencies(args.upscaler, args.remove_bg)
        validate_scale(args.upscaler, scale_factor)
    elif args.remove_bg:
        # Just background removal, no upscaling
        validate_dependencies(args.upscaler, remove_bg=True)
    else:
        print("❌ Error: Must specify --scale or --remove-bg (or both)", file=sys.stderr)
        sys.exit(1)
    
    input_path = Path(args.input)
    input_file_size = validate_input_file(input_path)
    output_path = determine_output_path(input_path, args.output, args.remove_bg, scale_factor is not None)
    
    # Print configuration
    print_header(args.upscaler, args)
    
    # Load and validate input image
    img, alpha_channel, original_format = load_and_validate_image(input_path)
    
    # Processing workflow
    with Stopwatch() as sw:
        upscaled_img = img
        final_alpha = alpha_channel
        
        # Step 1: Upscaling (if requested)
        if scale_factor:
            # Estimate and display memory requirements
            original_width, original_height = img.size
            estimated_gb = estimate_memory_usage(original_width, original_height, scale_factor)
            new_width = original_width * scale_factor
            new_height = original_height * scale_factor
            
            print(f"\n🔬 Processing:")
            print(f"   Upscaling: {original_width}×{original_height} → {new_width}×{new_height}")
            print(f"   Estimated memory: ~{estimated_gb:.1f}GB")
            
            # Create upscaler
            upscaler, model_desc = create_upscaler(args.upscaler, scale_factor, args)
            
            # Upscale
            upscaled_img, upscaled_alpha = perform_upscaling(
                upscaler, model_desc, img, alpha_channel, sw
            )
            final_alpha = upscaled_alpha
            
            # Optional quality enhancement
            upscaled_img = apply_quality_enhancement(
                upscaled_img, img, scale_factor, args, sw
            )
        
        # Step 2: Background removal (if requested)
        if args.remove_bg:
            # Remove background from the (potentially upscaled) image
            bg_removed_img, bg_alpha = perform_background_removal(upscaled_img, args, sw)
            upscaled_img = bg_removed_img
            final_alpha = bg_alpha  # Background removal generates new alpha
    
    # Save and report results
    save_and_report(upscaled_img, final_alpha, output_path, input_file_size, args)


if __name__ == '__main__':
    main()