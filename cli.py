"""
Command-line interface for upscale_tools.

This is a THIN CLI layer - it only handles argument parsing and calls
the core functions. All actual logic lives in other modules.
"""

import argparse
import sys
from pathlib import Path

from .upscaler import ImageUpscaler
from .waifu2x_upscaler import Waifu2xUpscaler, WAIFU2X_AVAILABLE
from .image_io import load_image, save_image, get_image_info
from .utils import check_dependencies, estimate_memory_usage
from .stopwatch import Stopwatch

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
        description='AI-powered image upscaling using Real-ESRGAN or Waifu2x',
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
                       default='4x',
                       help='Upscaling factor (default: 4x). Both engines support 2x and 4x')
    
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
                       default=95,
                       metavar='Q',
                       help='JPEG quality 0-100 (default: 95)')
    
    return parser.parse_args()


def main():
    """CLI entry point for upscale_tools."""
    args = parse_args()
    
    # Validate upscaler choice and dependencies
    if args.upscaler == 'realesrgan':
        deps_ok, error_msg = check_dependencies()
        if not deps_ok:
            print(error_msg, file=sys.stderr)
            sys.exit(1)
    elif args.upscaler == 'waifu2x':
        if not WAIFU2X_AVAILABLE:
            print(
                "❌ Waifu2x dependencies not installed!\n\n"
                "Install with: pip install waifu2x-python\n",
                file=sys.stderr
            )
            sys.exit(1)
    
    # Parse scale
    scale_factor = int(args.scale.replace('x', ''))
    
    # Validate scale for selected upscaler
    if args.upscaler == 'realesrgan' and scale_factor not in (2, 4):
        print(f"❌ Error: Real-ESRGAN only supports 2x and 4x scaling, got {scale_factor}x", file=sys.stderr)
        sys.exit(1)
    if args.upscaler == 'waifu2x' and scale_factor not in (2, 4):
        print(f"❌ Error: Waifu2x only supports 2x and 4x scaling, got {scale_factor}x", file=sys.stderr)
        sys.exit(1)
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)
    
    # Get input file size
    input_file_size = input_path.stat().st_size

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        # Default: add "_upscaled" suffix
        output_path = input_path.parent / f"{input_path.stem}_upscaled{input_path.suffix}"
    
    # Print header
    engine_name = "Real-ESRGAN" if args.upscaler == 'realesrgan' else "Waifu2x"
    print(f"🤖 AI Image Upscaling ({engine_name})")
    print(f"   Input: {input_path}")
    print(f"   Output: {output_path}")
    print(f"   Scale: {args.scale}")
    if args.upscaler == 'realesrgan':
        print(f"   Model: {args.model}")
    else:
        noise_labels = {0: "none", 1: "low", 2: "medium", 3: "high"}
        print(f"   Noise reduction: {noise_labels[args.noise]}")
        if args.tta:
            print(f"   TTA mode: enabled (slower, higher quality)")
    
    # Load image using our image_io module
    print(f"\n📂 Loading image...")
    try:
        img, alpha_channel, original_format = load_image(input_path)
        
        if alpha_channel is not None:
            print(f"   ✓ Transparency detected - alpha channel preserved")
        
        original_width, original_height = img.size
        print(f"   ✓ Loaded: {original_width}×{original_height} pixels")
        
    except (FileNotFoundError, IOError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Estimate memory usage
    estimated_gb = estimate_memory_usage(original_width, original_height, scale_factor)
    new_width = original_width * scale_factor
    new_height = original_height * scale_factor
    
    print(f"\n🔬 Processing:")
    print(f"   Upscaling: {original_width}×{original_height} → {new_width}×{new_height}")
    print(f"   Estimated memory: ~{estimated_gb:.1f}GB")
    
    # Initialize upscaler based on selection
    try:
        with Stopwatch() as sw:
            if args.upscaler == 'realesrgan':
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
                model_desc = "Waifu2x-ncnn-vulkan"
            
            device_info = upscaler.get_device_info()
            print(f"   Device: {device_info}")
            
            print(f"\n⏳ Loading AI model ({model_desc})...")
            upscaler.load_model()
            print(f"   ✓ Model loaded")
            sw.lap("Model load")
            
            print(f"\n🤖 Running neural network upscaling...")
            upscaled_img, upscaled_alpha = upscaler.upscale(img, alpha_channel)

            print(f"   ✓ Upscaling complete! ({upscaled_img.size[0]}×{upscaled_img.size[1]})")
            sw.lap("Upscaling")

            # --- Optional quality enhancement ---
            if args.enhance:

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
                #
                # The upscaled_alpha channel will be recombined with the enhanced RGB
                # image when saving, preserving transparency correctly.
                
                # Convert PIL -> BGR (numpy)
                lr_bgr = pil_to_bgr(img)           # Original low-res RGB (no alpha)
                hr_bgr = pil_to_bgr(upscaled_img)  # Upscaled RGB (no alpha)
                hr_refined = qe.refine_bgr(
                    hr_bgr, lr_bgr, scale_factor,
                    enable_quality=True,
                    quality_strength=args.enhance_strength,
                    enable_backprojection=args.backproj,
                    auto_preclean="auto"
                )
                # Convert back to PIL
                upscaled_img = bgr_to_pil(hr_refined)
                print(f"   ✓ Quality enhancement complete")
                sw.lap("Quality enhancement")
        
    except RuntimeError as e:
        print(f"\n❌ Upscaling failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Save output using our image_io module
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


if __name__ == '__main__':
    main()