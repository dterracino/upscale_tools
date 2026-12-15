# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- Removed the inline preview widget and `show_image_job_preview` after widget rendering exhausted ChatGPT context in live testing. Native previews remain available for model visual evaluation.
- Removed the MCP image download widget and its private chunk tool. Result calls now return processing and local persistence metadata.
- Removed the duplicate Real-ESRGAN module from `legacy/`. Use the `upscale_tools` package for its public API.

### Fixed

- Preload CUDA DLLs before creating Windows background-removal sessions so ONNX Runtime can use the GPU in a fresh process.
- Pin the GPU extra to the CUDA 12 build of ONNX Runtime 1.24.4 so background removal can share the PyTorch CUDA 12.8 libraries.
- Expose the native preview tool for model visual evaluation when requested.
- Rejected MCP images now report their dimensions and the input pixel limit for the selected operation.
- Rejected MCP image attachments report their HTTPS hostname so operators can configure the source without exposing its download link.
- Fixed `--enhance` crashing after upscaling. The unsharp mask now selects entire RGB pixels.
- Waifu2x now passes `--tta` through to the Vulkan executable.
- CLI background removal now combines its mask with existing transparency, including transparency resized during upscaling.

### Changed

- Documented the single-worker deployment, restart recovery, and the Phase 2 T-shirt profile and drop-folder requirements.
- Archived the early code review, issue tracker, legacy comparison, and completed enhancement fix. Added a documentation index for current references and open work.
- MCP deployments can preserve a separate standalone background-removal pixel limit when increasing limits for selected upscalers.
- Added explicit upscaling modes `--mode cpu`, `--mode gpu`, and `--mode auto`. The default `auto` uses a supported GPU when available and falls back to CPU for Real-ESRGAN and Spandrel. `--gpu-id` now accepts only non-negative device IDs or `auto`.
- Waifu2x rejects explicit CPU mode and reports a clear error when auto mode finds no Vulkan GPU.
- Moved package metadata and dependency profiles to `pyproject.toml`, added the `upscale-tools` command, and enabled strict Pyright for runtime code.
- The CLI and one-shot Python helper share model selection and inference, and optional ML backends load only when used.
- CLI diagnostics report native and delivered scale, device, precision, and tiling. The PowerShell launcher uses the repository venv.
- Pinned the tested Torch/Torchvision pair, BasicSR revision, and Waifu2x wrapper used by the TTA integration.

- **Restructured to standard nested package layout** - Source files moved from project root into `upscale_tools/` subdirectory
  - `python -m upscale_tools` now works correctly from the project root
  - Added `main.py` at project root as a thin runner for `python main.py [args]`
  - Moved `waifu2x_ncnn_vulkan_binaries/` into the package folder (required for correct relative path resolution)
  - Fixed `tests/test_cli_args.py` `sys.path` depth to match new layout
  - `tests/` remains at the project root per convention

### Added

- Added opt-in CLI JSON sidecars containing effective processing settings, input/output metadata, and stage timings.
- Added an opt-in public HTTPS attachment policy that supports changing source hostnames, pins validated destination IPs, and audits hostnames without logging signed URLs.
- MCP submissions can request an original-resolution PNG preview. Retrieve available previews as native MCP image content while the production image retains its selected encoding.
- MCP image jobs can save named production files to an operator-configured directory. Save a completed temporary job with `save_image_job` without reprocessing it.
- Added optional `upscaler-mcp` stdio and worker commands with a durable SQLite queue, typed image operations, status polling, and chunked full-resolution downloads.
- Added optional Spandrel support for native 4× NMKD Superscale, 4× real-world SwinIR-M, 2× classical SwinIR-M, and 4× Real-ESRGAN Anime 6B. The adapter verifies checkpoint hashes and tiles inference to limit memory use.
- **Waifu2x upscaler support** - New alternative upscaling engine alongside Real-ESRGAN
  - Created `waifu2x_upscaler.py` with `Waifu2xUpscaler` class
  - Integrates with `waifu2x-python` wrapper for `waifu2x-ncnn-vulkan` executable
  - Bundled pre-built Windows binaries in `waifu2x_ncnn_vulkan_binaries/windows/`
  - Auto-detects bundled executable, falls back to system PATH
  - Supports 2x and 4x upscaling
  - Noise reduction levels -1 to 3 (no effect, none, low, medium, high)
  - Test-Time Augmentation (TTA) mode for higher quality (8x slower)
  - Vulkan GPU support (NVIDIA, AMD, Intel) and CPU fallback
  - Uses temporary files for PIL Image ↔ file-based API conversion
  - Alpha channel preservation using high-quality Lanczos interpolation
  - Helpful error messages for CPU mode failures (known waifu2x-ncnn-vulkan issue)
- **CLI enhancements** for dual upscaler support
  - `--upscaler {realesrgan,waifu2x}` - Select which upscaling engine to use
  - `--noise {-1,0,1,2,3}` - Waifu2x noise reduction level (default: 0)
  - `--tta` - Enable Waifu2x Test-Time Augmentation mode
  - Added warnings about Waifu2x CPU mode compatibility issues
- **New dependencies**
  - Added `waifu2x-python>=0.0.1` to requirements.txt and requirements-gpu.txt
  - Bundled waifu2x-ncnn-vulkan v20250915 Windows binaries (no separate installation needed)
  - Download instructions in requirements-gpu.txt for other platforms or missing binaries
- **Comprehensive documentation**
  - Created README.md with installation instructions, usage examples, and engine comparison
  - Documented both Real-ESRGAN and Waifu2x workflows
  - Added Python API usage examples for both upscalers
- **Test coverage**
  - Created `tests/test_waifu2x_upscaler.py` with 14 unit tests (all passing)
  - Tests use real waifu2x-python implementation with bundled binaries
  - Tests cover initialization, validation, model loading, upscaling, alpha channels, and error handling
  - Removed unnecessary mocking - tests now verify actual functionality
  - Total test suite: 211 tests, all passing
- **Public API exports**
  - Exported `Waifu2xUpscaler` class in `__init__.py` for library usage
- **AI Background Removal** - New feature for removing backgrounds from images
  - Created `bg_remove.py` with `BackgroundRemover` class
  - Uses rembg library with U-2-Net deep learning models
  - 7 specialized models available:
    - `u2net` - General purpose, best overall quality (default, ~176MB)
    - `u2netp` - Faster/lighter version (~4.7MB)
    - `u2net_human_seg` - Optimized for human portraits
    - `u2net_cloth_seg` - Best for clothing and fashion
    - `silueta` - Clean silhouette extraction
    - `isnet-general-use` - High accuracy general model
    - `isnet-anime` - Specialized for anime/illustrations
  - Optional alpha matting for better edge quality
  - Combines with existing alpha channels for transparent inputs
  - GPU and CPU support
  - Can be combined with upscaling in single workflow
- **CLI background removal support**
  - `--remove-bg` - Enable background removal
  - `--bg-model {model}` - Select specific model (default: u2net)
  - `--alpha-matting` - Enable alpha matting for better edges
  - `--scale` made optional - can now remove backgrounds without upscaling
  - Smart output path suffixes (`_nobg`, `_upscaled_nobg`)
  - Automatically forces PNG output format for transparency preservation
- **Background removal Python API**
  - `remove_background()` - One-shot convenience function
  - `BackgroundRemover` class for advanced control
  - Exported in `__init__.py` for library usage
- **Enhanced constants configuration**
  - Added `REMBG_MODELS` list with all supported models
  - Added `DEFAULT_BG_MODEL = 'u2net'`
  - Added alpha matting defaults (thresholds, erosion size)
  - Added `ERROR_REMBG_DEPS` template
- **Background removal test coverage**
  - Created `tests/test_bg_remove.py` with 22 unit tests
  - Tests cover all 7 models, alpha matting, error handling
  - Uses mocking to avoid requiring rembg installation
- **Updated dependencies**
  - Added `rembg>=2.0.0` to requirements.txt
  - Added `rembg[gpu]>=2.0.0` to requirements-gpu.txt

### Fixed

- **Waifu2x module import** - Corrected from `waifu2x` to `waifu2x_python` (actual package name)
- **Waifu2x API implementation** - Rewrote to use file-based `waifu2x-python` API instead of PIL-based
  - Added temp file handling for input/output conversion
  - Proper error handling for subprocess failures
  - Added CPU mode failure detection with helpful error messages
- **Waifu2x noise level validation** - Updated to accept -1 to 3 (was 0 to 3)
- **Test suite compatibility** - Fixed all waifu2x tests to work with real implementation
  - Updated test expectations for actual API behavior
  - Removed outdated mocking patterns
  - Fixed noise level validation test (-2 is invalid, not -1)
- **Memory estimation bug** in `utils.py`
  - Changed from megabytes divided by 1000 to bytes divided by 1024³
  - Now correctly calculates binary gigabytes (GiB) instead of decimal GB
  - Provides more accurate memory usage warnings
- **Scale parameter validation** in `upscaler.py`
  - Added validation in `ImageUpscaler.__init__()` to reject invalid scale values
  - Now raises `ValueError` if scale is not 2 or 4
  - Prevents confusing errors later in the processing pipeline
- **Windows encoding issue** in CLI
  - Removed emoji from CLI description that caused UnicodeEncodeError on Windows
  - Changed description from "🤖 AI-powered..." to "AI-powered..."
  - Ensures `--help` works correctly on all Windows terminals

### Changed

- **CLI help text** now shows engine-specific options clearly
  - Options prefixed with `[Real-ESRGAN]` or `[Waifu2x]` to indicate applicability
  - Improved examples showing both upscaling engines
  - Better default value documentation

### Refactored

- **Code architecture improvements** following DRY (Don't Repeat Yourself) and SoC (Separation of Concerns) principles
  - Created `constants.py` module to centralize all magic numbers, error messages, and configuration
    - Consolidated duplicate error message templates (3 occurrences reduced to 1)
    - Extracted memory estimation constants (`MEMORY_INTERMEDIATE_MULTIPLIER`, `BYTES_PER_PIXEL_RGB_FP32`, `BYTES_PER_GIB`)
    - Unified scale validation constants (`SUPPORTED_SCALES = (2, 4)`)
    - Centralized Waifu2x configuration (`WAIFU2X_NOISE_LEVELS`, `WAIFU2X_NOISE_LABELS`)
  - Refactored Real-ESRGAN model configuration using `@dataclass`
    - Replaced hardcoded model parameters with `ModelConfig` dataclass
    - Model configurations now declarative and easily extensible
    - All model URLs, scales, and architecture params in one place (`REALESRGAN_MODELS`)
  - Refactored CLI `main()` function (200+ lines → 50 lines)
    - Broke monolithic function into 9 focused helper functions:
      - `validate_dependencies()` - Dependency validation
      - `validate_scale()` - Scale parameter validation  
      - `validate_input_file()` - File existence and permissions
      - `determine_output_path()` - Output path logic
      - `print_header()` - Configuration display
      - `load_and_validate_image()` - Image I/O with error handling
      - `create_upscaler()` - Upscaler instantiation
      - `perform_upscaling()` - Core upscaling workflow
      - `apply_quality_enhancement()` - Optional post-processing
      - `save_and_report()` - Output and result reporting
    - Each function has single responsibility and is independently testable
    - Improved readability and maintainability
  - Updated all modules to use shared constants
    - `utils.py` now imports from `constants.py`
    - `upscaler.py` uses `REALESRGAN_MODELS` configuration
    - `waifu2x_upscaler.py` uses error templates and validation constants
    - `cli.py` uses constants throughout for DRY compliance
  - Fixed test imports to use proper package imports
    - Changed `from stopwatch import Stopwatch` to `from upscale_tools.stopwatch import Stopwatch`
    - Removed path manipulation workarounds
    - Tests now work correctly with package structure

## [Previous Versions]

See git history or previous documentation for changes before this changelog was created.
