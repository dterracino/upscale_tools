"""
Unit tests for quality_enhance.py module.

This test suite verifies:
- pil_to_bgr(): Converts PIL Image to BGR numpy array (RGB only, no alpha)
- bgr_to_pil(): Converts BGR numpy array back to PIL Image
- QualityEnhancer.refine_bgr(): Applies quality enhancement to BGR images
- Alpha channel is correctly excluded from enhancement operations
"""

import unittest
import numpy as np
from PIL import Image

from upscale_tools.quality_enhance import pil_to_bgr, bgr_to_pil, QualityEnhancer


class TestConversionFunctions(unittest.TestCase):
    """Test suite for PIL ↔ BGR conversion functions."""
    
    def test_pil_to_bgr_rgb_image(self):
        """Test converting RGB PIL image to BGR numpy array."""
        # Create a simple RGB image
        img = Image.new('RGB', (10, 10), color=(255, 0, 0))  # Red
        
        # Convert to BGR
        bgr = pil_to_bgr(img)
        
        # Verify it's a numpy array
        self.assertIsInstance(bgr, np.ndarray)
        
        # Verify shape (height, width, 3 channels)
        self.assertEqual(bgr.shape, (10, 10, 3))
        
        # Verify dtype
        self.assertEqual(bgr.dtype, np.uint8)
        
        # Verify BGR conversion (red in RGB becomes red in BGR at channel 2)
        # BGR format: channel 0=Blue, 1=Green, 2=Red
        self.assertEqual(bgr[0, 0, 2], 255)  # Red channel
        self.assertEqual(bgr[0, 0, 1], 0)    # Green channel
        self.assertEqual(bgr[0, 0, 0], 0)    # Blue channel
    
    def test_pil_to_bgr_strips_alpha(self):
        """Test that pil_to_bgr strips alpha channel (converts RGBA to RGB)."""
        # Create RGBA image with transparency
        img = Image.new('RGBA', (10, 10), color=(255, 0, 0, 128))  # Red, 50% transparent
        
        # Convert to BGR
        bgr = pil_to_bgr(img)
        
        # Verify it's 3 channels (alpha stripped)
        self.assertEqual(bgr.shape, (10, 10, 3))
        
        # Verify RGB values are preserved (alpha is discarded)
        self.assertEqual(bgr[0, 0, 2], 255)  # Red channel
    
    def test_bgr_to_pil_conversion(self):
        """Test converting BGR numpy array to PIL Image."""
        # Create BGR numpy array (blue image)
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255  # Blue channel in BGR
        
        # Convert to PIL
        img = bgr_to_pil(bgr)
        
        # Verify it's a PIL Image
        self.assertIsInstance(img, Image.Image)
        
        # Verify mode is RGB
        self.assertEqual(img.mode, 'RGB')
        
        # Verify size
        self.assertEqual(img.size, (10, 10))
        
        # Verify color conversion (blue in BGR becomes blue in RGB)
        pixels = img.getpixel((0, 0))
        self.assertEqual(pixels, (0, 0, 255))  # RGB blue
    
    def test_roundtrip_conversion(self):
        """Test that PIL → BGR → PIL preserves image data."""
        # Create test image with known pattern
        original = Image.new('RGB', (10, 10), color=(100, 150, 200))
        
        # Convert to BGR and back
        bgr = pil_to_bgr(original)
        result = bgr_to_pil(bgr)
        
        # Verify roundtrip preserves data
        self.assertEqual(result.mode, 'RGB')
        self.assertEqual(result.size, original.size)
        self.assertEqual(result.getpixel((0, 0)), original.getpixel((0, 0)))


class TestQualityEnhancer(unittest.TestCase):
    """Test suite for QualityEnhancer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.qe = QualityEnhancer()
    
    def test_refine_bgr_basic(self):
        """Test basic quality enhancement on BGR image."""
        # Create simple BGR image (100x100, red)
        hr_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        hr_bgr[:, :, 2] = 200  # Red channel
        
        # Create low-res version (50x50)
        lr_bgr = np.zeros((50, 50, 3), dtype=np.uint8)
        lr_bgr[:, :, 2] = 200  # Red channel
        
        result = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2)
        
        # Verify output format
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, hr_bgr.shape)
        self.assertEqual(result.dtype, np.uint8)
    
    def test_refine_bgr_disabled(self):
        """Test that disabling enhancement returns unchanged image."""
        # Create test image
        hr_bgr = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        lr_bgr = np.random.randint(0, 255, (25, 25, 3), dtype=np.uint8)
        
        # Apply with enhancement disabled
        result = self.qe.refine_bgr(
            hr_bgr, lr_bgr, scale=2,
            enable_quality=False
        )
        
        # Verify output is unchanged
        np.testing.assert_array_equal(result, hr_bgr)
    
    def test_refine_bgr_three_channels_only(self):
        """Test that refine_bgr expects exactly 3 channels (no alpha)."""
        # Create BGR image with correct shape
        hr_bgr = np.zeros((50, 50, 3), dtype=np.uint8)
        lr_bgr = np.zeros((25, 25, 3), dtype=np.uint8)
        
        result = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2)
        self.assertEqual(result.shape[2], 3)
    
    def test_refine_bgr_with_backprojection(self):
        """Test quality enhancement with back-projection enabled."""
        hr_bgr = np.full((100, 100, 3), 128, dtype=np.uint8)
        lr_bgr = np.full((50, 50, 3), 64, dtype=np.uint8)

        refined = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2)
        without_backprojection = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2, enable_backprojection=False)

        self.assertEqual(refined.shape, hr_bgr.shape)
        self.assertEqual(refined.dtype, np.uint8)
        self.assertLess(float(refined.mean()), float(without_backprojection.mean()))

    def test_quality_strength_clamping(self):
        """Test that quality strength is properly clamped to 0-100."""
        hr_bgr = np.ones((50, 50, 3), dtype=np.uint8) * 128
        lr_bgr = np.ones((25, 25, 3), dtype=np.uint8) * 128
        
        for requested, clamped in ((-10, 0), (150, 100)):
            with self.subTest(requested=requested):
                result = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2, quality_strength=requested)
                expected = self.qe.refine_bgr(hr_bgr, lr_bgr, scale=2, quality_strength=clamped)
                np.testing.assert_array_equal(result, expected)



class TestAlphaChannelExclusion(unittest.TestCase):
    """Test suite verifying alpha channels are correctly excluded from enhancement."""
    
    def test_rgba_conversion_strips_alpha(self):
        """Verify that converting RGBA to BGR strips the alpha channel."""
        # Create RGBA image
        rgba_img = Image.new('RGBA', (10, 10), color=(255, 0, 0, 128))
        
        # Convert to BGR
        bgr = pil_to_bgr(rgba_img)
        
        # Verify alpha is stripped (3 channels only)
        self.assertEqual(bgr.shape[2], 3)
        
        # Verify RGB values are preserved
        self.assertEqual(bgr[0, 0, 2], 255)  # Red
        self.assertEqual(bgr[0, 0, 1], 0)    # Green
        self.assertEqual(bgr[0, 0, 0], 0)    # Blue
    
    def test_quality_enhancement_workflow_preserves_alpha_separation(self):
        """
        Test the full workflow: RGB image is enhanced, alpha stays separate.
        
        This simulates the workflow in cli.py:
        1. Image loaded as RGB + separate alpha
        2. Both upscaled separately
        3. Only RGB processed by quality enhancement
        4. Alpha remains unchanged
        5. Both recombined when saving
        """
        # Simulate upscaled RGB image (no alpha)
        upscaled_rgb = Image.new('RGB', (200, 200), color=(100, 150, 200))
        
        # Simulate upscaled alpha (separate grayscale image)
        upscaled_alpha = Image.new('L', (200, 200), 128)  # 50% transparency
        
        # Simulate original low-res RGB (no alpha)
        original_rgb = Image.new('RGB', (100, 100), color=(100, 150, 200))
        
        # Convert to BGR for quality enhancement (alpha not included)
        hr_bgr = pil_to_bgr(upscaled_rgb)
        lr_bgr = pil_to_bgr(original_rgb)
        
        # Apply quality enhancement (only to RGB)
        qe = QualityEnhancer()
        enhanced_bgr = qe.refine_bgr(hr_bgr, lr_bgr, scale=2)

        # Convert back to PIL
        enhanced_rgb = bgr_to_pil(enhanced_bgr)
        
        # Verify enhanced image is RGB only (no alpha)
        self.assertEqual(enhanced_rgb.mode, 'RGB')
        
        # Verify alpha remains unchanged and separate
        self.assertEqual(upscaled_alpha.mode, 'L')
        self.assertEqual(upscaled_alpha.getpixel((0, 0)), 128)
        
        # Simulate recombining for save (like save_image does)
        final_image = enhanced_rgb.copy()
        final_image.putalpha(upscaled_alpha)
        
        # Verify final image has both RGB and alpha
        self.assertEqual(final_image.mode, 'RGBA')
        rgba_pixel = final_image.getpixel((0, 0))
        self.assertEqual(len(rgba_pixel), 4)  # R, G, B, A
        self.assertEqual(rgba_pixel[3], 128)  # Alpha preserved


if __name__ == '__main__':
    unittest.main()
