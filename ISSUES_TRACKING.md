# Issues Tracking - upscale_tools

Quick reference for issues discovered in code review.

## 🔴 Critical & High Priority

### 1. Memory Estimation Calculation Bug

- **File:** `utils.py:62` and `legacy/upscale_tools.py:230`
- **Status:** 🔴 OPEN
- **Impact:** Incorrect memory estimates shown to users
- **Details:**

  ```python
  # Current (confusing):
  input_mb = (width * height * 3 * 4) / 1e6
  total_mb = input_mb + output_mb + intermediate_mb
  return total_mb / 1000  # MB to GB?
  
  # Should be:
  input_bytes = width * height * 3 * 4
  output_bytes = (width * scale) * (height * scale) * 3 * 4
  intermediate_bytes = input_bytes * 8
  total_bytes = input_bytes + output_bytes + intermediate_bytes
  return total_bytes / (1024 ** 3)  # Bytes to GiB
  ```

- **Effort:** 15 minutes
- **Priority:** HIGH

---

### 2. Missing Input Validation (Scale Parameter)

- **File:** `upscaler.py:33`, `utils.py:65`
- **Status:** 🔴 OPEN
- **Impact:** Could cause crashes or unexpected behavior with invalid scales
- **Details:** Users can pass `scale=100` or `scale=-1` with no validation
- **Fix:**

  ```python
  def __init__(self, scale: int = 4, ...):
      if scale not in (2, 4):
          raise ValueError(f"Scale must be 2 or 4, got {scale}")
      self.scale = scale
  ```

- **Effort:** 10 minutes
- **Priority:** HIGH

---

### 3. Inconsistent Error Messages (CLI Flags)

- **File:** `legacy/upscale_tools.py:155` vs `upscaler.py:151`
- **Status:** 🔴 OPEN
- **Impact:** Confusing error messages with wrong flag names
- **Details:**
  - Legacy says: `--upscale 2x`
  - Current CLI uses: `--scale 2x`
  - Error messages don't match actual CLI
- **Fix:** Update error messages or remove legacy code
- **Effort:** 5 minutes
- **Priority:** HIGH

---

### 4. Missing Test Coverage

- **Files:** `upscaler.py`, `image_io.py`, `cli.py`
- **Status:** 🔴 OPEN
- **Impact:** Core modules lack tests, potential for undetected bugs
- **Missing Tests:**
  - `ImageUpscaler.load_model()` error cases
  - `ImageUpscaler.upscale()` with various image modes
  - `save_image()` format conversion edge cases
  - `get_image_info()` error handling
  - CLI argument parsing edge cases
- **Effort:** 3-4 hours
- **Priority:** HIGH

---

## 🟡 Medium Priority

### 5. Inconsistent Type Hints

- **Files:** Multiple (`image_io.py`, etc.)
- **Status:** 🟡 OPEN
- **Impact:** Code style inconsistency
- **Details:** Mix of `str | Path` (3.10+) and `Optional[X]` (3.8+)
- **Fix:** Choose one style and apply consistently
- **Effort:** 30 minutes
- **Priority:** MEDIUM

---

### 6. Stopwatch Import Without Package Context

- **File:** `cli.py:16`
- **Status:** 🟡 OPEN
- **Impact:** Breaks modularity, import path assumptions
- **Details:** `from stopwatch import Stopwatch` assumes file in Python path
- **Fix:** Use `from .stopwatch import Stopwatch` or add to requirements
- **Effort:** 5 minutes
- **Priority:** MEDIUM

---

### 7. Legacy Code Duplication

- **File:** `legacy/upscale_tools.py`
- **Status:** 🟡 OPEN
- **Impact:** Maintenance burden, code duplication
- **Details:** Entire module duplicates main code
- **Options:**
  1. Delete if unused
  2. Add deprecation notice
  3. Consolidate shared code
- **Effort:** 1 hour
- **Priority:** MEDIUM

---

### 8. Path Validation Missing

- **File:** `cli.py:85-95`
- **Status:** 🟡 OPEN
- **Impact:** Could write to unsafe locations
- **Details:** No validation of file paths before operations
- **Fix:** Add path validation helper
- **Effort:** 30 minutes
- **Priority:** MEDIUM

---

### 9. Magic Numbers Not Named

- **File:** `utils.py:59`, `legacy/upscale_tools.py:227`
- **Status:** 🟡 OPEN
- **Impact:** Code readability
- **Details:** `intermediate_mb = input_mb * 8` - what is 8?
- **Fix:**

  ```python
  INTERMEDIATE_FEATURE_MULTIPLIER = 8  # Based on 23 RRDB blocks
  intermediate_mb = input_mb * INTERMEDIATE_FEATURE_MULTIPLIER
  ```

- **Effort:** 15 minutes
- **Priority:** MEDIUM

---

## 🟢 Low Priority / Enhancements

### 10. Missing Project Documentation

- **Files:** Repository root
- **Status:** 🟢 OPEN
- **Impact:** New user onboarding, discoverability
- **Missing:**
  - README.md with installation/usage
  - CHANGELOG.md for versions
  - examples/ directory
  - CONTRIBUTING.md
- **Effort:** 2 hours
- **Priority:** LOW

---

### 11. Long main() Function

- **File:** `cli.py:71-187` (116 lines)
- **Status:** 🟢 OPEN
- **Impact:** Code readability, testability
- **Details:** Function does too many things
- **Fix:** Extract smaller functions:
  - `validate_paths()`
  - `load_and_validate_image()`
  - `perform_upscaling()`
  - `save_and_report()`
- **Effort:** 1 hour
- **Priority:** LOW

---

### 12. Model Configuration Could Use Dataclass

- **File:** `upscaler.py:79-99`
- **Status:** 🟢 OPEN
- **Impact:** Code maintainability
- **Details:** Model config using if/elif, could be data-driven
- **Fix:** Use dataclass for model configs
- **Effort:** 30 minutes
- **Priority:** LOW

---

### 13. Broad Exception Catching

- **File:** `image_io.py:141`, `image_io.py:43`
- **Status:** 🟢 OPEN
- **Impact:** Could hide unexpected errors
- **Details:** Catching bare `Exception`
- **Fix:** Catch specific exceptions (`OSError`, `ValueError`, etc.)
- **Effort:** 15 minutes
- **Priority:** LOW

---

### 14. show_laps() Silent on Empty

- **File:** `stopwatch.py:133`
- **Status:** 🟢 OPEN
- **Impact:** User confusion
- **Details:** Returns silently when no laps recorded
- **Fix:** Show "(No laps recorded)" message
- **Effort:** 5 minutes
- **Priority:** LOW

---

### 15. Test Import Error

- **File:** `tests/test_image_io.py`
- **Status:** 🟢 OPEN
- **Impact:** Test doesn't run
- **Details:** Test discovery shows import error
- **Fix:** Investigate and fix import
- **Effort:** 15 minutes
- **Priority:** LOW

---

### 16. Stopwatch as Standalone Package

- **File:** `stopwatch.py`
- **Status:** 🟢 OPEN
- **Impact:** Code reusability
- **Details:** Generic utility that could be separate package
- **Options:**
  1. Publish to PyPI
  2. Document as vendored code
  3. Add attribution if adapted
- **Effort:** 2-4 hours (if publishing)
- **Priority:** LOW

---

## Summary Statistics

| Priority | Count | Status |
|----------|-------|--------|
| 🔴 High | 4 | All Open |
| 🟡 Medium | 6 | All Open |
| 🟢 Low | 7 | All Open |
| **Total** | **17** | **17 Open** |

## Estimated Total Effort

- High Priority: ~4.5 hours
- Medium Priority: ~3.5 hours  
- Low Priority: ~6.5 hours
- **Grand Total: ~14.5 hours**

## Recommended Action Plan

### Week 1: Critical Fixes

1. Fix memory estimation bug (15 min)
2. Add scale validation (10 min)
3. Fix error message inconsistencies (5 min)
4. Start test coverage for `upscaler.py` (2 hours)

**Total: ~2.5 hours**

### Week 2: Medium Priority

1. Fix type hint consistency (30 min)
2. Fix stopwatch import (5 min)
3. Add path validation (30 min)
4. Extract magic numbers (15 min)
5. Continue test coverage (2 hours)

**Total: ~3.5 hours**

### Week 3: Polish & Documentation

1. Add README and docs (2 hours)
2. Review and clean legacy code (1 hour)
3. Refactor long functions (1 hour)
4. Complete remaining issues (1 hour)

**Total: ~5 hours**

---

**Document Created:** 2025-10-13  
**Last Updated:** 2025-10-13  
**Next Review:** After addressing high-priority issues
