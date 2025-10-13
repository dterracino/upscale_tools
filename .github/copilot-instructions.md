# Copilot Instructions for upscale_tools

This repository contains AI-powered image upscaling tools using Real-ESRGAN. These instructions help Copilot understand the codebase architecture and development practices.

## Project Overview

**Purpose**: Provide intelligent image upscaling that predicts realistic high-resolution details using Real-ESRGAN, rather than simple pixel interpolation.

**Key Technologies**:
- PyTorch for ML framework
- Real-ESRGAN for upscaling models
- PIL (Pillow) for image processing
- Python 3.8+ with type hints

## Architecture & Design Principles

### Module Organization

The codebase follows a **clean separation of concerns** with thin layers:

1. **`upscaler.py`** - Core `ImageUpscaler` class containing all ML logic
2. **`image_io.py`** - Image loading/saving with transparency handling
3. **`utils.py`** - Utility functions (dependency checks, memory estimation, one-shot upscaling)
4. **`cli.py`** - THIN CLI layer that only handles argument parsing; all logic delegated to other modules
5. **`__init__.py`** - Public API exports
6. **`tests/`** - Comprehensive unit tests with mocks

### Key Design Patterns

- **Separation of Concerns**: CLI is deliberately thin; no business logic in CLI
- **Transparency Preservation**: Alpha channels are extracted, processed separately, and restored
- **Optional Dependencies**: ML dependencies (torch, realesrgan) are optional; code handles missing deps gracefully
- **Mock-Friendly Testing**: Tests use mocks to avoid requiring heavy ML dependencies

## Code Style Guidelines

### Type Hints

**ALWAYS use type hints** for function signatures:

```python
def upscale_image(img: Image.Image, scale: int = 4, 
                 alpha: Optional[Image.Image] = None) -> Tuple[Image.Image, Optional[Image.Image]]:
```

### Docstrings

Use **comprehensive docstrings** with Args, Returns, Raises sections:

```python
def load_image(filepath: str | Path) -> Tuple[Image.Image, Optional[Image.Image], Optional[str]]:
    """
    Load an image and handle transparency properly.
    
    Args:
        filepath: Path to the image file
        
    Returns:
        Tuple of (rgb_image, alpha_channel, original_format)
        
    Raises:
        FileNotFoundError: If the file doesn't exist
    """
```

### Comments

- Use comments to explain **WHY**, not WHAT
- Prefer descriptive variable/function names over comments
- Use comments for non-obvious design decisions or gotchas

Example from the codebase:
```python
# NOTE: Installing basicsr from GitHub instead of PyPI because the PyPI version
# (1.4.2) has a bug with modern torchvision. The GitHub version has the fix!
```

### Error Handling

- Raise exceptions with **helpful, actionable error messages**
- Include installation instructions in dependency errors
- Use specific exception types (FileNotFoundError, IOError, ValueError)

## Testing Guidelines

### Test Location

- All tests in `tests/` directory
- Test files named `test_*.py`
- Run with: `python -m unittest discover upscale_tools/tests`

### Test Strategy

1. **Unit Testing**: Test each function in isolation
2. **Mocking**: Use `unittest.mock.patch` to mock ML dependencies
3. **Edge Cases**: Test boundary conditions (small/large images, missing deps)
4. **Integration Tests**: Validate cross-function behavior
5. **Type Validation**: Verify return types match type hints

### Test Requirements

- Tests should run **quickly** (no GPU, no model downloads)
- Minimal dependencies: Pillow and numpy only
- Use mocks for torch/realesrgan dependencies

Example test pattern:
```python
@patch('upscale_tools.upscaler.ImageUpscaler')
def test_upscale_image_calls_upscaler(mock_upscaler_class):
    """Test that upscale_image properly delegates to ImageUpscaler."""
    # Setup mock
    mock_instance = MagicMock()
    mock_upscaler_class.return_value = mock_instance
    
    # Call function
    img = Image.new('RGB', (100, 100))
    upscale_image(img, scale=4)
    
    # Verify behavior
    mock_upscaler_class.assert_called_once()
```

## Dependencies & Installation

### Core Dependencies

- **torch, torchvision**: ML framework (optional at runtime)
- **realesrgan, basicsr**: AI upscaling models (optional at runtime)
- **Pillow, numpy**: Always required
- **rich**: CLI output formatting

### Dependency Handling

- Check dependencies with `check_dependencies()` function
- Handle missing dependencies gracefully with helpful error messages
- Tests mock ML dependencies to avoid requiring installation

## Common Patterns

### Alpha Channel Handling

Transparency must be preserved throughout processing:

```python
# Load with alpha extraction
img, alpha, fmt = load_image('input.png')

# Process RGB only
upscaled_img, upscaled_alpha = upscaler.upscale(img, alpha)

# Restore alpha when saving
save_image(upscaled_img, 'output.png', alpha=upscaled_alpha)
```

### Memory Estimation

Estimate memory before processing to warn users:

```python
estimated_gb = estimate_memory_usage(width, height, scale_factor)
if estimated_gb > 8:
    print(f"⚠️  Estimated memory usage: {estimated_gb:.1f} GB")
```

### GPU/CPU Selection

Support both GPU and CPU with auto-detection:

```python
# gpu_id=None: auto-detect
# gpu_id=-1: force CPU
# gpu_id=0,1,...: specific GPU
upscaler = ImageUpscaler(gpu_id=None)
```

## API Design

### Public API (in `__init__.py`)

Export only the most useful functions/classes:
- `ImageUpscaler` - Main class
- `upscale_image` - One-shot convenience function
- `load_image`, `save_image` - Image I/O
- `check_dependencies`, `estimate_memory_usage` - Utilities

### Function Naming

- Use descriptive, action-oriented names
- Avoid abbreviations unless standard (e.g., `img` for image)
- Use underscore_case for functions/variables

## CLI Guidelines

The CLI in `cli.py` is **intentionally thin**:

- Parse arguments only
- Delegate ALL logic to other modules
- Provide helpful output with emoji icons (🤖, ✓, ❌, etc.)
- Show progress and memory estimates

**DON'T** add business logic to CLI - it should only orchestrate calls to other modules.

## Error Messages

Make error messages **helpful and actionable**:

```python
error_msg = (
    "❌ AI upscaling dependencies not installed!\n\n"
    "Required packages: torch, torchvision, realesrgan, basicsr\n\n"
    "Installation options:\n"
    "  • CPU (works everywhere, slow): pip install torch torchvision realesrgan basicsr\n"
    "  • GPU (fast, needs NVIDIA): see https://pytorch.org/get-started/locally/\n\n"
    f"Error details: {MISSING_PACKAGE}"
)
```

## Performance Considerations

- Real-ESRGAN processes entire images at once (tile=0) for speed
- Memory usage scales with: `input_size + (scale^2 * input_size) + intermediate_features`
- Provide memory estimates before processing
- Support CPU fallback for systems without GPU

## Contributing Code

When adding new features:

1. **Follow existing patterns** - maintain consistency with current architecture
2. **Add type hints** - all function signatures should have types
3. **Write tests** - use mocks to avoid ML dependency requirements
4. **Update docstrings** - explain Args, Returns, Raises
5. **Keep CLI thin** - business logic goes in modules, not CLI
6. **Handle errors gracefully** - provide actionable error messages

## Examples of Good Code in This Repo

- **Thin CLI pattern**: See `cli.py` - all logic delegated to other modules
- **Alpha channel handling**: See `image_io.py` - extract, process, restore
- **Optional dependencies**: See `upscaler.py` - graceful ImportError handling
- **Helpful errors**: See `utils.py` `check_dependencies()` - actionable error messages
- **Comprehensive tests**: See `tests/test_utils.py` - 21 tests with mocks
