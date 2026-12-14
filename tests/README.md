# Unit Tests for upscale_tools

This directory contains comprehensive unit tests for the upscale_tools package.

## Running Tests

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or to run specific test modules:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_quality_enhance tests.test_upscale_session -v
```

## Test Coverage

### test_upscaler.py

Provides complete coverage of the `upscaler.py` module with 27 test cases:

#### TestImageUpscalerInit (10 tests)

- Tests initialization with default parameters
- Tests custom scale, model_name, and gpu_id parameters
- Tests device selection (CPU auto-detect, GPU auto-detect, specific GPU, force CPU)
- Tests ImportError when dependencies are missing
- Tests initialization with all parameters

#### TestImageUpscalerLoadModel (7 tests)

- Tests model loading with different model names (RealESRGAN_x4plus, x2plus, RealESRNet_x4plus)
- Tests ValueError for unknown models
- Tests custom model_path parameter
- Tests upsampler configuration (tile, tile_pad, pre_pad, half, device)
- Uses mocks to avoid requiring actual model downloads

#### TestImageUpscalerUpscale (6 tests)

- Tests basic upscaling without alpha channel
- Tests upscaling with alpha channel (Lanczos resizing)
- Tests RuntimeError when model not loaded
- Tests GPU out of memory error handling with helpful message
- Tests that other RuntimeErrors are re-raised
- Validates image format conversions (RGB to BGR and back)

#### TestImageUpscalerGetDeviceInfo (3 tests)

- Tests device info for CPU mode
- Tests device info for GPU mode (with name and VRAM)
- Tests device info with default GPU index

#### TestImageUpscalerIntegration (4 tests)

- Tests that ImageUpscaler can be imported
- Tests typical workflow: init -> load_model -> upscale
- Tests all documented model names work
- Tests device consistency throughout the workflow

### test_image_io.py

Provides complete coverage of the `image_io.py` module with 44 test cases:

#### TestLoadImage (12 tests)

- Tests image loading functionality
- Validates handling of RGB, RGBA, LA, and palette images
- Tests transparency detection and alpha channel extraction
- Validates support for PNG, JPEG, and WebP formats
- Tests error handling for missing and invalid files
- Verifies alpha channel values are preserved correctly

#### TestSaveImage (15 tests)

- Tests image saving functionality
- Validates format-specific options (PNG, JPEG, WebP)
- Tests alpha channel handling and restoration
- Validates JPEG quality parameter
- Tests automatic format detection from file extension
- Verifies alpha channel is resized when dimensions don't match
- Tests error handling for invalid paths
- Ensures original image is not modified during save

#### TestGetImageInfo (11 tests)

- Tests metadata extraction without fully loading images
- Validates detection of image dimensions, format, and mode
- Tests transparency detection for various image types
- Validates error handling for missing and invalid files
- Verifies efficient operation without loading full image data

#### TestImageIOIntegration (6 tests)

- Integration tests for the image_io module
- Validates load/save roundtrip operations
- Tests alpha channel preservation through multiple operations
- Validates format conversion workflows (PNG → JPEG → WebP)
- Verifies get_image_info matches loaded image properties

### test_utils.py

Provides complete coverage of the `utils.py` module with 21 test cases:

#### TestCheckDependencies (4 tests)

- Tests dependency checking functionality
- Validates behavior when dependencies are available/missing
- Verifies error messages contain installation instructions

#### TestEstimateMemoryUsage (7 tests)

- Tests memory estimation calculations
- Validates scaling behavior with different image sizes
- Tests with both 2x and 4x upscale factors
- Verifies output is in GB units
- Tests edge cases (small/large images)

#### TestUpscaleImage (8 tests)

- Tests the one-shot upscale_image() convenience function
- Validates parameter handling (scale, alpha, model_name, gpu_id)
- Tests with and without alpha channel
- Verifies proper integration with ImageUpscaler class
- Uses mocks to avoid requiring ML dependencies

#### TestUtilsIntegration (2 tests)

- Integration tests for the utils module
- Validates imports and cross-function behavior

## Requirements

Use Python 3.12 and one of the runtime profiles in the [project README](../README.md#installation). Enhancement tests use real OpenCV and NumPy. Waifu2x integration tests use the Vulkan executable and its model files.

## Test Strategy

Tests use the following strategies:

- **Unit testing**: Each function is tested in isolation
- Some tests stub inference so they can exercise the rest of the pipeline without a model download.
- **Edge case testing**: Tests cover various input scenarios
- **Integration testing**: Cross-function behavior is validated
- **Type checking**: Return types are validated

The CLI enhancement regression stubs inference and runs the real filtering and image output code.
