# Quality Enhancement Integration Fix

## Summary

This document describes the issues found in the quality enhancement integration and how they were fixed.

## Issues Found

### 1. Duplicate `--quality` Argument Definition

**Problem:**

- Line 44 in `cli.py`: `--quality` was defined as a boolean flag (`action='store_true'`) for enabling quality enhancement
- Line 75-79 in `cli.py`: `--quality` was redefined as an integer type (0-100) for JPEG quality
- This caused an argparse conflict where the second definition overwrote the first

**Impact:**

- Users couldn't enable quality enhancement properly
- The boolean flag was lost, replaced by an integer parameter
- Passing `quality=args.quality` to `save_image()` would pass a boolean instead of the expected JPEG quality integer

### 2. Incorrect Stopwatch Import

**Problem:**

- Line 16: `from stopwatch import Stopwatch` (absolute import)
- The stopwatch module is local to the package, requiring a relative import

**Impact:**

- CLI would fail to run with `ModuleNotFoundError: No module named 'stopwatch'`

## Solutions Implemented

### 1. Renamed Quality Enhancement Arguments

**Changes:**

- `--quality` (boolean) → `--enhance` (boolean)
- `--quality-strength` → `--enhance-strength`
- `--quality` (integer) → `--jpeg-quality`

**Rationale:**

- Separates quality enhancement feature from JPEG output quality
- Makes the CLI more intuitive and self-documenting
- Eliminates argparse conflict

### 2. Fixed Stopwatch Import

**Change:**

- `from stopwatch import Stopwatch` → `from .stopwatch import Stopwatch`

**Rationale:**

- Uses proper relative import for package-local module
- Ensures CLI can run successfully

### 3. Updated All References

Updated throughout `cli.py`:

- `args.quality` → `args.enhance` (for enhancement check)
- `args.quality_strength` → `args.enhance_strength` (for enhancement strength)
- `quality=args.quality` → `quality=args.jpeg_quality` (in save_image call)
- Display messages updated to use `args.jpeg_quality`

## Testing

Created comprehensive test suite in `tests/test_cli_args.py` with 11 test cases:

1. `test_enhance_flag_default` - Verify `--enhance` defaults to False
2. `test_enhance_flag_enabled` - Verify `--enhance` can be enabled
3. `test_enhance_strength_default` - Verify `--enhance-strength` defaults to 60
4. `test_enhance_strength_custom` - Verify custom enhance strength works
5. `test_backproj_default` - Verify back-projection defaults to True
6. `test_no_backproj_flag` - Verify `--no-backproj` disables back-projection
7. `test_jpeg_quality_default` - Verify `--jpeg-quality` defaults to 95
8. `test_jpeg_quality_custom` - Verify custom JPEG quality works
9. `test_enhance_and_jpeg_quality_separate` - Verify both parameters work independently
10. `test_all_quality_options_together` - Verify all quality options work together
11. `test_input_required` - Verify input argument is required

**Test Results:** All 161 tests passing (150 existing + 11 new)

## CLI Usage Examples

### Before (Broken)

```bash
# This was broken - quality was overloaded
python -m upscale_tools input.jpg --quality --quality 90
# Error: --quality expects an integer, not just a flag
```

### After (Fixed)

```bash
# Enable quality enhancement
python -m upscale_tools input.jpg --enhance

# Enable quality enhancement with custom strength
python -m upscale_tools input.jpg --enhance --enhance-strength 80

# Disable back-projection but keep other enhancements
python -m upscale_tools input.jpg --enhance --no-backproj

# Set JPEG output quality (independent of enhancement)
python -m upscale_tools input.jpg --jpeg-quality 90

# Combine quality enhancement with JPEG quality
python -m upscale_tools input.jpg --enhance --enhance-strength 75 --jpeg-quality 90
```

## Verification

All changes verified with:

- ✅ All 161 unit tests passing
- ✅ CLI help displays correctly
- ✅ Python syntax validation passed
- ✅ Manual testing of argument parsing
- ✅ No breaking changes to existing functionality (except intentional renames)

## Migration Guide

For users upgrading from the broken version:

| Old (Broken) | New (Fixed) |
| ------------- | ------------- |
| `--quality` (for enhancement) | `--enhance` |
| `--quality-strength` | `--enhance-strength` |
| `--quality` (for JPEG) | `--jpeg-quality` |

Note: The old `--quality` flag never worked correctly due to the conflict, so this is a breaking change that actually enables functionality that was previously broken.
