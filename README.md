# upscale_tools

AI-powered image upscaling and background removal using Real-ESRGAN, Waifu2x, and rembg.

See the [documentation index](docs/README.md) for the MCP reference, production specification, and open work.

## Features

- **Upscaling engines**
  - **Real-ESRGAN**: Best for photographs and general-purpose upscaling (2x, 4x)
  - **Waifu2x**: Originally designed for anime/illustrations, also works on photos (2x, 4x)
  - **Spandrel**: Optional NMKD Superscale, SwinIR, and Real-ESRGAN Anime 6B checkpoints
  
- **AI Background Removal**: Remove backgrounds from images using advanced deep learning models
  - 7 specialized models (general, human, cloth, anime, etc.)
  - Optional alpha matting for better edge quality
  - Can be combined with upscaling in a single workflow

- **Optional Quality Enhancement**: Sharpen, local contrast enhancement (CLAHE), and back-projection refinement

- **Transparency Support**: Automatically preserves and creates PNG alpha channels

- **GPU Acceleration**: Supports CUDA for fast processing

- **CPU Fallback**: Works on systems without GPU support

## Installation

On Windows, create the repository venv with Python 3.12.

```powershell
py -3.12 -m venv .venv
```

### CPU PyTorch

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[backends,cpu]' --extra-index-url https://download.pytorch.org/whl/cpu
```

### NVIDIA GPU with CUDA 12.8

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[backends,gpu]' --extra-index-url https://download.pytorch.org/whl/cu128
```

`pyproject.toml` defines the package, runtime extras, and pinned PyTorch/Torchvision pair and BasicSR revision. The existing `requirements.txt` and `requirements-gpu.txt` commands select the same extras and wheel index. The install provides `upscale-tools.exe` in the venv's `Scripts` directory. On Windows, `./run.ps1 image.png --scale 4x` uses the repository venv even when launched from another directory. The `python -m upscale_tools` examples below assume that venv is active.

Real-ESRGAN and Spandrel use PyTorch. Waifu2x uses Vulkan and automatically uses the bundled Windows executable under `upscale_tools/waifu2x_ncnn_vulkan_binaries/windows/`. For other platforms, install `waifu2x-ncnn-vulkan` with its matching model files and make the executable available to `waifu2x-python`. Select CPU inference with `--mode cpu`. [Waifu2x Vulkan releases](https://github.com/nihui/waifu2x-ncnn-vulkan/releases)

The GPU extra pins ONNX Runtime GPU 1.24.4 to match the PyTorch CUDA 12.8 runtime. On Windows, background removal preloads CUDA and cuDNN before opening its ONNX Runtime session. This also covers standalone `--remove-bg` runs. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)

## Usage

### Optional Spandrel checkpoints

Install the extra after setting up the CPU or GPU runtime profile.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[spandrel]'
.\run.ps1 image.png --upscaler spandrel --model nmkd-superscale-4x --scale 4x -o nmkd.png
.\run.ps1 image.png --upscaler spandrel --model swinir-real-4x --scale 4x -o swinir-real.png
.\run.ps1 image.png --upscaler spandrel --model swinir-classical-2x --scale 2x -o swinir-classical.png
.\run.ps1 image.png --upscaler spandrel --model RealESRGAN_x4plus_anime_6B --scale 4x -o anime.png
```

These checkpoints run at their listed native scales. Spandrel defaults to `swinir-real-4x` when no model is specified. It runs in FP32 with 256-pixel tiles and 32 pixels of extra context around each tile. The package checks each checkpoint's SHA-256 before loading. The cache is `~/.cache/upscale-tools` by default or the directory set in `UPSCALE_TOOLS_MODEL_CACHE`.

NMKD uses the OpenModelDB checkpoint hash to verify its mirror. SwinIR and Anime 6B use their authors' release artifacts. [NMKD checkpoint metadata](https://openmodeldb.info/models/4x-NMKD-Superscale) · [SwinIR release](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) · [Anime 6B release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4)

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
python -m upscale_tools image.png --scale 4x --mode cpu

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

### JSON processing sidecar

Add `--write-sidecar` to save UTF-8 JSON alongside the processed image.

```powershell
.\run.ps1 .\input.png --scale 4x --enhance --output .\artwork.png --write-sidecar
```

The sidecar is `artwork.png.json`. Append `.json` to the full output filename when locating it from another app. The CLI writes the sidecar after saving the image and returns an error if metadata publication fails. Use the sidecar after the command exits successfully.

- `schema_version` is `1`. `upscale_tools_version` identifies the producing version.
- `input` and `output` contain the filename, dimensions, detected or encoded format, byte length, and alpha-channel flag. `jpeg_quality` is populated for JPEG output.
- `upscale` contains the backend, resolved model, checkpoint filename and SHA-256 when available, device, native and delivered scales, precision, and tiling. Waifu2x identifies its model family and records the denoise level and TTA.
- `enhancement` reports the applied strength and back-projection option. `background_removal` reports the rembg model and alpha-matting settings. Operations that did not run are `null`.
- `timings_seconds` contains elapsed wall-clock seconds for `load_image`, `upscale_model_load`, `upscale`, `enhancement`, `background_model_load`, `background_removal`, and `save_image` when those stages run. `total` covers image loading through saving and reporting.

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
- `--upscaler {realesrgan,waifu2x,spandrel}` - Choose upscaling engine (default: realesrgan)
- `--scale {2x,4x}` - Upscaling factor (optional if only removing background)
- `--mode {cpu,gpu,auto}` - Select the upscaling device policy. `cpu` forces CPU inference for Real-ESRGAN and Spandrel. `gpu` requires an available GPU. `auto` is the default and falls back to CPU for Real-ESRGAN and Spandrel when there is no GPU. Waifu2x requires a Vulkan GPU.
- `--gpu-id ID|auto` - Select a non-negative GPU index or use `auto` for the first GPU visible to the backend. Explicit GPU IDs are incompatible with `--mode cpu`. An unavailable explicit ID is an error when the backend can see other GPUs.
- `--output PATH` - Output file path (default: adds "_upscaled" suffix)
- `--format {png,jpg,webp}` - Output format (default: same as input)
- `--jpeg-quality Q` - JPEG quality 0-100 (default: 95)
- `--write-sidecar` - Write versioned processing metadata to `<output filename>.json`.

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

Waifu2x CPU mode is disabled because the bundled executable can crash. Use `--mode gpu` for Waifu2x on a Vulkan GPU or `--upscaler realesrgan --mode cpu` for CPU upscaling. [Upstream Waifu2x CPU crash](https://github.com/nihui/waifu2x-ncnn-vulkan/pull/252)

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

## Private MCP server

Install the optional MCP extra into the repository environment after selecting the image backends. Run the worker and the stdio server with the same private state directory.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[mcp]'
.\.venv\Scripts\upscaler-mcp.exe --root .\.cache\mcp worker --mode gpu --gpu-id 0
.\.venv\Scripts\upscaler-mcp.exe --root .\.cache\mcp serve
```

The client normally launches `serve` itself as a stdio subprocess. Use `config.json` inside the state directory to set the owner, enabled models, queue and pixel limits, and attachment policy. A trusted personal deployment can set `"attachment_policy": "public_https"` to accept new public attachment hosts without editing the configuration. The default `allowlist` mode also requires an exact match in `attachment_origins`. Both modes require HTTPS on port 443, reject non-public IPv4 and IPv6 answers, connect to a validated IP using the original TLS hostname, and disallow redirects. The server logs hostnames and limits download time, bytes, and decoded image dimensions. For local and SSH acceptance tests, set `fixture_directory` to a dedicated fixture folder and submit its files as `file:` URIs. Leave fixture access unset for live operation. Use `UPSCALE_TOOLS_MODEL_CACHE` and `U2NET_HOME` to point to pre-staged model caches.

Use `model_max_native_pixels` and `model_max_output_pixels` to set working-resolution and delivered-resolution limits per upscale model. Use `max_background_only_input_pixels` to keep a separate input limit for standalone background removal. The `get_image_capabilities` tool reports the effective input limit for each model and scale.

To save production artwork, add `output_directory` to the existing `config.json` and reload both the worker and stdio server. Choose an absolute directory writable by the service account, separate from the temporary `files` directory, on a filesystem that supports hard links. For example, on Windows add `"output_directory": "D:/Artwork/Ready"`. Keep the existing attachment policy and model limits in the same configuration.

Submit a `name` such as `This Is Fine` to save the encoded result automatically after processing. Poll `get_image_job_status` and use `get_image_job_result` to read the filename, server-local path, size, hash, and processing settings. Unnamed jobs keep their temporary expiration. Call `save_image_job` with a job ID and a name to persist an existing result without rerunning processing. A failed automatic save leaves the encoded image available for retry until its temporary expiration.

Set `output.preview: true` for a processed PNG at the original input dimensions. If `get_image_job_result` reports `preview_available`, call `get_image_job_preview` with the same job ID for model visual evaluation. It returns a single native MCP image block. Preview PNGs preserve processed alpha and expire with temporary job data. The 7 MiB raw preview limit leaves room for base64 encoding and tunnel metadata. A preview above that limit is unavailable and the production result still completes. [Secure MCP Tunnel limits](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels#limits) · [ChatGPT preview compatibility](docs/Upscaler-MCP-Production-Specification.md#chatgpt-preview-compatibility)

Names allow ordinary spaces and Unicode. Use at most 100 characters and 180 UTF-8 bytes. Paths, device names, trailing spaces or periods, and conflicting image extensions are rejected. A matching extension is accepted and replaced with the encoder's canonical spelling. Existing files get numbered alternatives such as `This Is Fine (2).png`. Repeating a save for the same job and case-insensitive name returns its existing file. Saved artwork has no automatic expiration. See the [production specification](docs/Upscaler-MCP-Production-Specification.md).

Each state directory is for a private, trusted operator deployment. The configured owner comes from the server configuration. For access by distinct operators, use separate state directories or add a transport with trusted per-user identity before sharing the deployment. See the [MCP reference](docs/MCP_PLAN.md) for request options, the job lifecycle, and the local, SSH, and ChatGPT verification sequence.

On the GPU server, start one worker with `--gpu-id 0`. The queue processes jobs serially. Keep using `D:\upscaler-mcp\state` for the worker and stdio service after a restart so they reopen the same job records and staged inputs. See the [MCP reference](docs/MCP_PLAN.md#queue-and-persistence) for lease recovery.

## Architecture

Import `ImageUpscaler`, `check_dependencies`, `estimate_memory_usage`, and `upscale_image` directly from `upscale_tools`.

- `model_registry.py` - Available checkpoints and their native and supported output scales
- `upscale_session.py` - Shared inference boundary for CLI and Python callers, with model reuse for sequential images
- `upscaler.py` - Real-ESRGAN implementation
- `waifu2x_upscaler.py` - Waifu2x implementation
- `bg_remove.py` - Background removal using rembg/U2-Net
- `image_io.py` - Image loading/saving with transparency handling
- `quality_enhance.py` - Post-processing enhancement (optional)
- `utils.py` - Utility functions (memory estimation, dependency checks)
- `constants.py` - Centralized configuration and constants (DRY principle)
- `cli.py` - Command-line arguments, file workflow, and terminal reporting
- `stopwatch.py` - Performance timing utility
- `tests/` - Comprehensive unit tests

## Testing

Install the `dev` extra after the selected runtime profile, then run strict Pyright and the test suite.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pyright
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Strict Pyright covers `upscale_tools/`, `main.py`, and the narrow third-party declarations under `typings/`. The runtime suite also exercises both upscalers, the shared session, transparency through CLI background removal, image I/O, and CLI `--enhance` with real OpenCV processing. Waifu2x integration tests exercise the Vulkan executable.

With the MCP extra installed, the suite also exercises legacy `ping`, modern discovery, client reconnect, durable job claims, and production save integrity, collision handling, recovery, and retention.

## Performance Tips

1. **Memory.** Real-ESRGAN prints a rough image-memory estimate before processing. Model weights and runtime overhead add to that estimate.
   - Use `--model RealESRGAN_x2plus --scale 2x` to reduce native inference size. The default 4× checkpoint still runs at native 4× before producing a requested 2× image.
   - Use `--mode cpu` if GPU memory is limited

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

- Python 3.12
- PyTorch 2.11.0 and Torchvision 0.26.0 using the matching CPU or CUDA wheels
- Real-ESRGAN 0.3.0+ (for upscaling)
- waifu2x-python 2.0.4 (for Waifu2x upscaling)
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
