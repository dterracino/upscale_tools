# upscale_tools

AI-powered image upscaling using Real-ESRGAN or Waifu2x.

## Features

- **Two Upscaling Engines:**
  - **Real-ESRGAN**: Best for photographs and general-purpose upscaling (2x, 4x)
  - **Waifu2x**: Originally designed for anime/illustrations, also works on photos (1x-32x)
  
- **Optional Quality Enhancement**: Sharpen, local contrast enhancement (CLAHE), and back-projection refinement

- **Transparency Support**: Automatically preserves PNG alpha channels

- **GPU Acceleration**: Supports CUDA (Real-ESRGAN) and Vulkan (Waifu2x) for fast processing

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

**Note**: Waifu2x uses CUDA/PyTorch for GPU acceleration. Both upscalers support GPU and CPU modes.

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

# Extreme upscaling
python -m upscale_tools small.png --upscaler waifu2x --scale 8x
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
```

## CLI Options

### General Options

- `input` - Input image file path (required)
- `--upscaler {realesrgan,waifu2x}` - Choose upscaling engine (default: realesrgan)
- `--scale {1x,2x,4x,8x,16x,32x}` - Upscaling factor (Real-ESRGAN: 2x/4x only)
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

- `--noise {0,1,2,3}` - Noise reduction level
  - `0` - None (default)
  - `1` - Low
  - `2` - Medium (good for compressed images)
  - `3` - High
- `--tta` - Enable Test-Time Augmentation (8x slower, higher quality)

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
- **Scales**: 1x (denoise only), 2x, 4x, 8x, 16x, 32x
- **Speed**: Moderate (use `--tta` for best quality, 8x slower)
- **Quality**: Very sharp, great for line art and text

**Tip**: Try both upscalers and compare results! Some images work better with Real-ESRGAN, others with Waifu2x.

## Architecture

The library follows clean separation of concerns:

- `upscaler.py` - Real-ESRGAN implementation
- `waifu2x_upscaler.py` - Waifu2x implementation
- `image_io.py` - Image loading/saving with transparency handling
- `quality_enhance.py` - Post-processing enhancement (optional)
- `utils.py` - Utility functions (memory estimation, dependency checks)
- `cli.py` - Thin CLI layer (argument parsing only, all logic delegated)
- `tests/` - Comprehensive unit tests

## Testing

Run the test suite:

```bash
python -m unittest discover tests -v
```

Test coverage includes:
- Image I/O with transparency handling
- CLI argument parsing
- Utility functions
- Quality enhancement
- Stopwatch timing utility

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
- Real-ESRGAN 0.3.0+
- waifu2x-ncnn-vulkan-python 1.0.0+
- OpenCV 4.9.0+ (for quality enhancement)
- Pillow 9.0.0+
- NumPy 1.21.0+

## License

See repository for license information.

## Credits

- **Real-ESRGAN**: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- **Waifu2x**: [nagadomi/waifu2x](https://github.com/nagadomi/waifu2x)
- **Waifu2x-ncnn-vulkan**: [nihui/waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan)
