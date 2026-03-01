# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Waifu2x upscaler support** - New alternative upscaling engine alongside Real-ESRGAN
  - Created `waifu2x_upscaler.py` with `Waifu2xUpscaler` class
  - Supports 2x and 4x upscaling
  - Noise reduction levels 0-3 (none, low, medium, high)
  - Test-Time Augmentation (TTA) mode for higher quality (8x slower)
  - GPU and CPU support with automatic device selection
  - Alpha channel preservation using Lanczos interpolation
- **CLI enhancements** for dual upscaler support
  - `--upscaler {realesrgan,waifu2x}` - Select which upscaling engine to use
  - `--noise {0,1,2,3}` - Waifu2x noise reduction level (default: 0)
  - `--tta` - Enable Waifu2x Test-Time Augmentation mode
- **New dependencies**
  - Added `waifu2x-python>=0.0.1` to requirements.txt and requirements-gpu.txt
- **Comprehensive documentation**
  - Created README.md with installation instructions, usage examples, and engine comparison
  - Documented both Real-ESRGAN and Waifu2x workflows
  - Added Python API usage examples for both upscalers
- **Test coverage**
  - Created `tests/test_waifu2x_upscaler.py` with 14 unit tests
  - Tests cover initialization, validation, upscaling, alpha channels, and error handling
  - Uses mocking to avoid requiring actual waifu2x-python installation for CI/CD
- **Public API exports**
  - Exported `Waifu2xUpscaler` class in `__init__.py` for library usage

### Fixed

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
