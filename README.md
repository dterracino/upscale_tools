# upscale_tools

AI-powered image upscaling and background removal using Real-ESRGAN, Waifu2x, and rembg.

## Features

- **Two Upscaling Engines:**
  - **Real-ESRGAN**: Best for photographs and general-purpose upscaling (2x, 4x)
  - **Waifu2x**: Originally designed for anime/illustrations, also works on photos (2x, 4x)
  
- **AI Background Removal**: Remove backgrounds from images using advanced deep learning models
  - 7 specialized models (general, human, cloth, anime, etc.)
  - Optional alpha matting for better edge quality
  - Can be combined with upscaling in a single workflow

- **Optional Quality Enhancement**: Sharpen, local contrast enhancement (CLAHE), and back-projection refinement

- **Transparency Support**: Automatically preserves and creates PNG alpha channels

- **GPU Acceleration**: Supports CUDA for fast processing

- **CPU Fallback**: Works on systems without GPU support

## Installation

### Option 1: CPU-only (works everywhere, slower)

```bash
pip install -r requirements.txt
```

### Option 2: GPU with CUDA (NVIDIA GPUs, faster)

```bash
pip install -r requirements-gpu.txt
```

**Important - Waifu2x Setup**: The `waifu2x-python` package requires the `waifu2x-ncnn-vulkan` binary executable:

1. Pre-built binaries are included in this repository at:
   - `waifu2x_ncnn_vulkan_binaries/windows/waifu2x-ncnn-vulkan.exe` (Windows)

2. If binaries are missing or you need them for Linux/macOS, download from:
   - [waifu2x-ncnn-vulkan releases](https://github.com/nihui/waifu2x-ncnn-vulkan/releases)
   - Extract to the `waifu2x_ncnn_vulkan_binaries/{platform}/` directory

3. The library will automatically detect and use the bundled executable

**Note**:

- Real-ESRGAN uses PyTorch with CUDA for GPU acceleration
- Waifu2x uses Vulkan for GPU acceleration (works with NVIDIA, AMD, and Intel GPUs)
- Both upscalers support GPU and CPU modes
- Waifu2x CPU mode may not work on all systems (use GPU mode: `--gpu-id 0`)

## Usage

### Command Line

#### Real-ESRGAN (Default)

```bash
# Basic 4x upscaling
python -m upscale_tools image.jpg

# Custom scale and output path
python -m upscale_tools image.png --scale 2x --output upscaled.png

# Choose different model
python -m upscale_tools image.jpg --scale 4x --model RealESRNet_x4plus

# Use CPU instead of GPU
python -m upscale_tools image.png --scale 4x --gpu-id -1

# With quality enhancement
python -m upscale_tools image.jpg --scale 4x --enhance --enhance-strength 80
```

#### Waifu2x (Alternative)

```bash
# Basic Waifu2x upscaling
python -m upscale_tools image.png --upscaler waifu2x --scale 2x

# With noise reduction (good for compressed images)
python -m upscale_tools image.jpg --upscaler waifu2x --scale 2x --noise 2

# High quality with TTA mode (slower but better)
python -m upscale_tools anime.png --upscaler waifu2x --scale 4x --tta
```

#### Background Removal

```bash
# Remove background only
python -m upscale_tools image.jpg --remove-bg

# Remove background with specific model
python -m upscale_tools portrait.jpg --remove-bg --bg-model u2net_human_seg

# Remove background with alpha matting (better edges)
python -m upscale_tools image.png --remove-bg --alpha-matting

# Upscale AND remove background in one command
python -m upscale_tools image.jpg --scale 4x --remove-bg

# Anime-specific background removal
python -m upscale_tools anime.png --remove-bg --bg-model isnet-anime
```

### Python Library

```python
from upscale_tools import ImageUpscaler, Waifu2xUpscaler, load_image, save_image

# Load image
img, alpha, fmt = load_image('input.png')

# Real-ESRGAN
upscaler = ImageUpscaler(scale=4, model_name='RealESRGAN_x4plus', gpu_id=0)
upscaler.load_model()
upscaled, upscaled_alpha = upscaler.upscale(img, alpha)
save_image(upscaled, 'output_realesrgan.png', alpha=upscaled_alpha)

# Waifu2x
upscaler = Waifu2xUpscaler(scale=2, noise=2, gpu_id=0, tta_mode=False)
upscaler.load_model()
upscaled, upscaled_alpha = upscaler.upscale(img, alpha)
save_image(upscaled, 'output_waifu2x.png', alpha=upscaled_alpha)

# Background Removal
from upscale_tools import BackgroundRemover, remove_background

# Simple one-shot function
rgba_img, alpha_mask = remove_background(img, model_name='u2net')
save_image(rgba_img, 'output_nobg.png', alpha=alpha_mask)

# Or use the class for more control
remover = BackgroundRemover(model_name='u2net_human_seg', alpha_matting=True)
remover.load_model()
rgba_img, alpha_mask = remover.remove_background(img)
save_image(rgba_img, 'output_nobg.png', alpha=alpha_mask)

# Combine upscaling and background removal
upscaled, upscaled_alpha = upscaler.upscale(img, alpha)
rgba_img, final_alpha = remover.remove_background(upscaled, upscaled_alpha)
save_image(rgba_img, 'output_upscaled_nobg.png', alpha=final_alpha)
```

## CLI Options

### General Options

- `input` - Input image file path (required)
- `--upscaler {realesrgan,waifu2x}` - Choose upscaling engine (default: realesrgan)
- `--scale {2x,4x}` - Upscaling factor (optional if only removing background)
- `--gpu-id ID` - GPU device ID (-1 for CPU, omit for auto-detect)
- `--output PATH` - Output file path (default: adds "_upscaled" suffix)
- `--format {png,jpg,webp}` - Output format (default: same as input)
- `--jpeg-quality Q` - JPEG quality 0-100 (default: 95)

### Real-ESRGAN Options

- `--model {RealESRGAN_x4plus,RealESRNet_x4plus,RealESRGAN_x2plus}` - Model selection
  - `RealESRGAN_x4plus` - Best general-purpose (default)
  - `RealESRNet_x4plus` - Sharper but can over-sharpen
  - `RealESRGAN_x2plus` - 2x upscaling for subtle enhancement

### Waifu2x Options

- `--noise {-1,0,1,2,3}` - Noise reduction level
  - `-1` - No effect (same as 0)
  - `0` - None (default)
  - `1` - Low
  - `2` - Medium (good for compressed images)
  - `3` - High
- `--tta` - Enable Test-Time Augmentation (8x slower, higher quality)

**Note**: Waifu2x CPU mode (`--gpu-id -1`) may fail on some systems. Use GPU mode (`--gpu-id 0`) if you encounter errors.

### Background Removal Options

- `--remove-bg` - Enable background removal
- `--bg-model {u2net,u2netp,u2net_human_seg,u2net_cloth_seg,silueta,isnet-general-use,isnet-anime}` - Model selection
  - `u2net` - General purpose, best overall quality (default)
  - `u2netp` - Faster, lightweight version
  - `u2net_human_seg` - Optimized for human portraits
  - `u2net_cloth_seg` - Optimized for clothing/fashion
  - `silueta` - General silhouette extraction
  - `isnet-general-use` - High accuracy general model
  - `isnet-anime` - Specialized for anime/illustrations
- `--alpha-matting` - Enable alpha matting for better edge quality (slower)

### Quality Enhancement Options

- `--enhance` - Enable quality enhancement (sharpen + local contrast + back-projection)
- `--enhance-strength 0-100` - Enhancement strength (default: 60)
- `--no-backproj` - Disable back-projection refinement

## When to Use Which Upscaler?

### Real-ESRGAN

- **Best for**: Photographs, realistic images, general purpose
- **Scales**: 2x, 4x
- **Speed**: Fast (optimized for batch processing)
- **Quality**: Excellent balance of detail and natural look

### Waifu2x

- **Best for**: Anime, illustrations, line art, pixel art
- **Also good for**: Photographs (try both and compare!)
- **Scales**: 2x, 4x
- **Speed**: Moderate (use `--tta` for best quality, 8x slower)
- **Quality**: Very sharp, great for line art and text

**Tip**: Try both upscalers and compare results! Some images work better with Real-ESRGAN, others with Waifu2x.

## Background Removal Models

Choose the right model for your use case:

### General Purpose

- **u2net** - Best overall quality, ~176MB model
- **u2netp** - Faster/lighter version, ~4.7MB model  
- **isnet-general-use** - High accuracy alternative

### Specialized Models

- **u2net_human_seg** - Optimized for human portraits and people
- **u2net_cloth_seg** - Best for clothing and fashion images
- **silueta** - Clean silhouette extraction
- **isnet-anime** - Specifically trained for anime and illustrations

**Tips**:

- Use `--alpha-matting` for better edge quality (especially with hair/fur)
- Combine with upscaling: `--scale 4x --remove-bg` for high-resolution transparent images
- Try different models if results aren't satisfactory
- PNG format is automatically used when removing backgrounds

## Architecture

The library follows clean separation of concerns:

- `upscaler.py` - Real-ESRGAN implementation
- `waifu2x_upscaler.py` - Waifu2x implementation
- `bg_remove.py` - Background removal using rembg/U2-Net
- `image_io.py` - Image loading/saving with transparency handling
- `quality_enhance.py` - Post-processing enhancement (optional)
- `utils.py` - Utility functions (memory estimation, dependency checks)
- `constants.py` - Centralized configuration and constants (DRY principle)
- `cli.py` - Thin CLI layer (argument parsing only, all logic delegated)
- `stopwatch.py` - Performance timing utility
- `tests/` - Comprehensive unit tests

## Testing

Run the test suite:

```bash
python -m unittest discover tests -v
```

Test coverage includes:

- Real-ESRGAN upscaler (15 tests)
- Waifu2x upscaler (14 tests)
- Background removal (22 tests)
- Image I/O with transparency handling (12 tests)
- CLI argument parsing (5 tests)
- Utility functions (21 tests)
- Quality enhancement (11 tests)
- Stopwatch timing utility (5 tests)

## Performance Tips

1. **Memory**: Upscaling uses significant memory. The tool estimates memory usage before processing.
   - Reduce scale factor if running out of memory
   - Use CPU mode (`--gpu-id -1`) if GPU memory is limited

2. **Speed**:
   - GPU is 10-100x faster than CPU
   - Real-ESRGAN is generally faster than Waifu2x
   - Waifu2x TTA mode (`--tta`) is 8x slower but higher quality

3. **Quality**:
   - For photos: Try Real-ESRGAN first
   - For anime/illustrations: Try Waifu2x first
   - For compressed images: Use Waifu2x with `--noise 2` or higher
   - For best quality: Use `--enhance` post-processing

## Requirements

- Python 3.8+
- PyTorch 2.0+ (CPU or GPU)
- Real-ESRGAN 0.3.0+ (for upscaling)
- waifu2x-python 0.0.1+ (for Waifu2x upscaling)
  - Requires waifu2x-ncnn-vulkan binary (included in repository)
- rembg 2.0.0+ (for background removal)
- OpenCV 4.9.0+ (for quality enhancement)
- Pillow 9.0.0+
- NumPy 1.21.0+

## License

See repository for license information.

## Credits

- **Real-ESRGAN**: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- **Waifu2x**: [nagadomi/waifu2x](https://github.com/nagadomi/waifu2x)
- **Waifu2x-ncnn-vulkan**: [nihui/waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan)
- **Waifu2x Python wrapper**: [gleidsonnunes/waifu2x-python](https://github.com/gleidsonnunes/waifu2x-python)
- **rembg**: [danielgatis/rembg](https://github.com/danielgatis/rembg)
- **U-2-Net**: [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net)
