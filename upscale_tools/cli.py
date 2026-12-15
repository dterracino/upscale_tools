"""
Command-line interface for upscale_tools.

Parse arguments, manage files, and report progress for local image processing.
"""

import argparse
import sys
from pathlib import Path
from typing import Tuple

from PIL import Image

from . import __version__
from .image_io import load_image, resolve_output_format, save_image
from .image_operations import enhance_image, remove_background_pixels
from .model_registry import DEFAULT_MODELS, MODELS
from .sidecar import (
    BackgroundMetadata, EnhancementMetadata, ImageMetadata, UpscaleMetadata,
    sidecar_path, upscale_metadata, write_sidecar,
)
from .upscale_session import UpscaleRequest, UpscaleResult, UpscaleSession
from .stopwatch import Stopwatch
from .utils import estimate_memory_usage
from .constants import (
    WAIFU2X_NOISE_LABELS,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_ENHANCE_STRENGTH,
    REMBG_MODELS,
    DEFAULT_BG_MODEL,
    ERROR_REMBG_DEPS,
)

def format_file_size(bytes_size: int) -> str:
    """Format file size in human-readable format."""
    size = float(bytes_size)  # Convert to float for division
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"

def _parse_gpu_id(value: str) -> int | None:
    if value == 'auto':
        return None
    try:
        index = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('GPU ID must be a non-negative integer or auto.') from error
    if index < 0:
        raise argparse.ArgumentTypeError('GPU ID must be non-negative. Use --mode cpu for CPU processing.')
    return index


def parse_args() -> argparse.Namespace:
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

  # Checkpoint-based upscalers
  %(prog)s image.png --upscaler spandrel --model nmkd-superscale-4x --scale 4x
  %(prog)s image.png --upscaler spandrel --model swinir-classical-2x --scale 2x
  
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
                       choices=DEFAULT_MODELS,
                       default='realesrgan',
                       help='Which upscaling engine to use (default: realesrgan)')
    
    # Quality enhancement options
    parser.add_argument('--enhance', action='store_true', 
                       help='Enable quality enhancement (sharpen + local contrast + back-projection)')
    parser.add_argument('--enhance-strength', type=int, default=DEFAULT_ENHANCE_STRENGTH,
                       help='Quality enhancement strength (0-100, default 60)')
    parser.add_argument('--no-backproj', dest='backproj', action='store_false', 
                       help='Disable back-projection refinement')
    parser.set_defaults(backproj=True)

    # Upscaling options
    scales = sorted({scale for model in MODELS.values() for scale in model.output_scales})
    parser.add_argument('--scale',
                       choices=[f'{scale}x' for scale in scales],
                       default=None,
                       help='Upscaling factor supported by the selected model (optional for background removal)')
    
    # Checkpoint selection for Real-ESRGAN and Spandrel
    parser.add_argument('--model', 
                       choices=[model.model_id for model in MODELS.values() if model.engine != 'waifu2x'],
                       help='Checkpoint for the selected engine (defaults: RealESRGAN_x4plus or swinir-real-4x)')
    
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
    
    parser.add_argument('--mode', choices=('cpu', 'gpu', 'auto'), default='auto',
                       help='Upscaling device mode (default: auto). Waifu2x requires a Vulkan GPU.')
    parser.add_argument('--gpu-id', type=_parse_gpu_id, metavar='ID|auto',
                       help='GPU device ID or auto for the first available GPU (default: auto)')
    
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
    parser.add_argument('--write-sidecar', action='store_true',
                       help='Write processing metadata to <output filename>.json')
    
    args = parser.parse_args()
    if args.mode == 'cpu' and args.gpu_id is not None:
        parser.error('--gpu-id cannot select a device in CPU mode.')
    return args


# =============================================================================#
# Helper Functions (Separation of Concerns)
# =============================================================================#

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


def print_header(upscaler: str, args: argparse.Namespace) -> None:
    """
    Print processing header with configuration details.
    
    Args:
        upscaler: Which upscaler is being used
        args: Parsed command-line arguments
    """
    input_path = Path(args.input)
    output_path = determine_output_path(input_path, args.output, args.remove_bg, args.scale is not None)
    
    operations: list[str] = []
    if args.scale:
        engine_name = {'realesrgan': 'Real-ESRGAN', 'waifu2x': 'Waifu2x', 'spandrel': 'Spandrel'}[upscaler]
        operations.append(f"Upscaling ({engine_name})")
    if args.remove_bg:
        operations.append("Background Removal")
    
    title = "AI Image " + " + ".join(operations)
    
    print(f"{title}")
    print(f"   Input: {input_path}")
    print(f"   Output: {output_path}")
    
    if args.scale:
        print(f"   Scale: {args.scale}")
        
        if upscaler == 'waifu2x':
            print(f"   Noise reduction: {WAIFU2X_NOISE_LABELS[args.noise]}")
            print(f"   TTA: {'on' if args.tta else 'off'}")
        print(f"   Quality enhancement: {'on' if args.enhance else 'off'}")
    
    if args.remove_bg:
        print(f"   BG Model: {args.bg_model}")
        if args.alpha_matting:
            print(f"   Alpha matting: enabled")


def load_and_validate_image(input_path: Path) -> Tuple[Image.Image, Image.Image | None, str | None]:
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


def perform_upscaling(
    request: UpscaleRequest,
    img: Image.Image,
    alpha_channel: Image.Image | None,
    sw: Stopwatch
) -> UpscaleResult:
    """
    Perform the upscaling operation.
    
    Args:
        request: Selected backend and its settings
        img: Input image
        alpha_channel: Optional alpha channel
        sw: Stopwatch for timing
        
    Returns:
        Upscaled pixels and the effective upscaling configuration
        
    Raises:
        SystemExit: If upscaling fails
    """
    try:
        session = UpscaleSession(request)
        print(f"   Model: {session.model.label}")
        print(f"   Mode: {request.mode}, GPU selection: {request.gpu_id if request.gpu_id is not None else 'auto'}")
        print(f"   Scale: {request.scale}x output, {session.model.native_scale}x native")
        print(f"   Precision: {session.model.precision}; tiling: {session.model.tiling}")
        if session.model.engine == 'realesrgan':
            scale = max(request.scale, session.model.native_scale)
            estimate = estimate_memory_usage(img.width, img.height, scale)
            print(f"   Rough image-memory estimate: {estimate:.2f} GiB (excludes model and runtime overhead)")

        print(f"\n⏳ Loading AI model ({session.model.label})...")
        session.load_model()
        print(f"   Device: {session.device}")
        print(f"   ✓ Model loaded")
        sw.lap("upscale_model_load")
        
        print(f"\nRunning neural network upscaling...")
        result = session.upscale(img, alpha_channel)
        sw.lap("upscale")
        print(f"   ✓ Upscaling complete! ({result.image.width}×{result.image.height})")
        return result
        
    except (ImportError, RuntimeError, ValueError) as e:
        print(f"\n❌ Upscaling failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


def apply_quality_enhancement(
    upscaled_img: Image.Image,
    original_img: Image.Image,
    scale_factor: int,
    args: argparse.Namespace,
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
        Enhanced image
    """
    print(f"\n✨ Applying quality enhancement (strength={args.enhance_strength})...")
    
    enhanced_img = enhance_image(upscaled_img, original_img, scale_factor, args.enhance_strength, args.backproj)
    sw.lap("enhancement")
    print(f"   ✓ Quality enhancement complete")
    
    return enhanced_img


def perform_background_removal(
    img: Image.Image,
    alpha: Image.Image | None,
    args: argparse.Namespace,
    sw: Stopwatch
) -> tuple[Image.Image, Image.Image, BackgroundMetadata]:
    """
    Perform background removal on an image.
    
    Args:
        img: Input image (RGB)
        alpha: Existing transparency, if present
        args: Parsed command-line arguments
        sw: Stopwatch for timing
        
    Returns:
        Processed RGB image, alpha mask, and effective removal settings
        
    Raises:
        SystemExit: If background removal fails
    """
    print(f"\n🎭 Removing background...")
    print(f"   Model: {args.bg_model}")
    if args.alpha_matting:
        print(f"   Alpha matting: enabled (better edges)")
    
    try:
        from .bg_remove import BackgroundRemover

        # Create background remover
        bg_remover = BackgroundRemover(
            model_name=args.bg_model,
            alpha_matting=args.alpha_matting
        )
        
        # Load model
        print(f"   ⏳ Loading background removal model...")
        bg_remover.load_model()
        sw.lap("background_model_load")
        print(f"   ✓ Model loaded")
        
        result_rgb, alpha_mask = remove_background_pixels(bg_remover, img, alpha)
        sw.lap("background_removal")
        print(f"   ✓ Background removed")
        matting = bg_remover.alpha_matting
        settings = BackgroundMetadata(
            backend='rembg', model=bg_remover.model_name, alpha_matting=matting,
            alpha_matting_foreground_threshold=bg_remover.alpha_matting_foreground_threshold if matting else None,
            alpha_matting_background_threshold=bg_remover.alpha_matting_background_threshold if matting else None,
            alpha_matting_erode_size=bg_remover.alpha_matting_erode_size if matting else None,
        )
        return result_rgb, alpha_mask, settings

    except (ImportError, RuntimeError, ValueError) as e:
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
    args: argparse.Namespace,
    sw: Stopwatch,
) -> ImageMetadata:
    """
    Save the upscaled image and report results.
    
    Args:
        upscaled_img: The upscaled image
        upscaled_alpha: Optional upscaled alpha channel
        output_path: Where to save the output
        input_file_size: Original file size for comparison
        args: Parsed command-line arguments
        sw: Stopwatch for timing
        
    Raises:
        SystemExit: If saving fails
    """
    print(f"\n💾 Saving...")
    try:
        output_format = resolve_output_format(output_path, args.format)
        
        # Save using our image_io function
        save_image(
            upscaled_img,
            output_path,
            alpha=upscaled_alpha,
            format=output_format,
            quality=args.jpeg_quality
        )
        sw.lap("save_image")
        
        # Report what we saved
        has_alpha = output_format != 'JPEG' and (upscaled_alpha is not None or 'A' in upscaled_img.getbands())
        if has_alpha:
            print(f"   ✓ Alpha channel restored")
        
        if output_format == 'WEBP':
            print(f"   ✓ Saved as WebP (lossless)")
        elif output_format == 'JPEG':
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
        return ImageMetadata(
            filename=output_path.name, width=upscaled_img.width, height=upscaled_img.height,
            format=output_format, byte_length=output_file_size, has_alpha=has_alpha,
        )
        
    except IOError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


# =============================================================================#
# Main Entry Point
# =============================================================================#

def main() -> None:
    """CLI entry point for upscale_tools."""
    args = parse_args()
    
    # Parse scale factor (if scaling requested)
    scale_factor = int(args.scale.replace('x', '')) if args.scale else None
    
    if scale_factor is None and not args.remove_bg:
        print("❌ Error: Must specify --scale or --remove-bg (or both)", file=sys.stderr)
        sys.exit(1)

    if args.remove_bg:
        from .bg_remove import REMBG_AVAILABLE, REMBG_ERROR

        if not REMBG_AVAILABLE:
            print(ERROR_REMBG_DEPS.format(error=REMBG_ERROR), file=sys.stderr)
            sys.exit(1)
    
    input_path = Path(args.input)
    input_file_size = validate_input_file(input_path)
    output_path = determine_output_path(input_path, args.output, args.remove_bg, scale_factor is not None)
    metadata_path = sidecar_path(output_path) if args.write_sidecar else None
    if metadata_path is not None and metadata_path.resolve() == input_path.resolve():
        print("❌ Error: The sidecar path would overwrite the input image.", file=sys.stderr)
        sys.exit(1)
    
    # Print configuration
    print_header(args.upscaler, args)
    
    upscale: UpscaleMetadata | None = None
    enhancement: EnhancementMetadata | None = None
    background: BackgroundMetadata | None = None
    with Stopwatch() as sw:
        img, alpha_channel, original_format = load_and_validate_image(input_path)
        sw.lap("load_image")
        upscaled_img = img
        final_alpha = alpha_channel
        
        # Step 1: Upscaling (if requested)
        if scale_factor:
            request = UpscaleRequest(
                scale=scale_factor,
                engine=args.upscaler,
                model_id=args.model if args.upscaler != 'waifu2x' else None,
                gpu_id=args.gpu_id,
                noise=args.noise,
                tta=args.tta,
                mode=args.mode,
            )
            result = perform_upscaling(request, img, alpha_channel, sw)
            upscaled_img, final_alpha = result.image, result.alpha
            if metadata_path is not None:
                upscale = upscale_metadata(result, request)
            if args.enhance:
                args.enhance_strength = min(max(args.enhance_strength, 0), 100)
                upscaled_img = apply_quality_enhancement(upscaled_img, img, scale_factor, args, sw)
                enhancement = EnhancementMetadata(strength=args.enhance_strength, back_projection=args.backproj)
        
        # Step 2: Background removal (if requested)
        if args.remove_bg:
            # Remove background from the (potentially upscaled) image
            upscaled_img, final_alpha, background = perform_background_removal(upscaled_img, final_alpha, args, sw)

        output = save_and_report(upscaled_img, final_alpha, output_path, input_file_size, args, sw)

    if metadata_path is not None:
        timings = {stage: duration for stage, duration, _ in sw.laps}
        timings['total'] = sw.total_seconds
        try:
            write_sidecar(metadata_path, {
                'schema_version': 1,
                'upscale_tools_version': __version__,
                'input': ImageMetadata(
                    filename=input_path.name, width=img.width, height=img.height, format=original_format,
                    byte_length=input_file_size, has_alpha=alpha_channel is not None,
                ),
                'output': output,
                'upscale': upscale,
                'enhancement': enhancement,
                'background_removal': background,
                'jpeg_quality': args.jpeg_quality if output['format'] == 'JPEG' else None,
                'timings_seconds': timings,
            })
        except OSError as error:
            print(f"❌ Error: The image was saved, but writing the sidecar failed: {error}", file=sys.stderr)
            sys.exit(1)
        print(f"   Metadata: {metadata_path}")


if __name__ == '__main__':
    main()
