"""
Unit tests for utils.py module.

This test suite provides complete coverage of the utils module, including:
- check_dependencies(): Dependency verification
- estimate_memory_usage(): Memory estimation calculations
- upscale_image(): One-shot image upscaling function
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
from PIL import Image
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import from the package
import upscale_tools
from upscale_tools.utils import check_dependencies, estimate_memory_usage, upscale_image


class TestCheckDependencies(unittest.TestCase):
    """Test suite for check_dependencies() function."""
    
    def test_dependencies_available(self):
        """Test check_dependencies when all dependencies are available."""
        with patch('upscale_tools.upscaler.DEPENDENCIES_AVAILABLE', True):
            available, error_msg = check_dependencies()
            self.assertTrue(available)
            self.assertEqual(error_msg, "")
    
    def test_dependencies_missing(self):
        """Test check_dependencies when dependencies are missing."""
        test_error = "No module named 'torch'"
        with patch('upscale_tools.upscaler.DEPENDENCIES_AVAILABLE', False), \
             patch('upscale_tools.upscaler.MISSING_PACKAGE', test_error):
            available, error_msg = check_dependencies()
            self.assertFalse(available)
            self.assertIn("AI upscaling dependencies not installed", error_msg)
            self.assertIn("torch, torchvision, realesrgan, basicsr", error_msg)
            self.assertIn(test_error, error_msg)
    
    def test_error_message_contains_installation_instructions(self):
        """Test that error message contains helpful installation instructions."""
        with patch('upscale_tools.upscaler.DEPENDENCIES_AVAILABLE', False), \
             patch('upscale_tools.upscaler.MISSING_PACKAGE', "test error"):
            available, error_msg = check_dependencies()
            self.assertIn("pip install", error_msg)
            self.assertIn("pytorch.org", error_msg)
    
    def test_return_type(self):
        """Test that check_dependencies returns a tuple of (bool, str)."""
        with patch('upscale_tools.upscaler.DEPENDENCIES_AVAILABLE', True):
            result = check_dependencies()
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 2)
            self.assertIsInstance(result[0], bool)
            self.assertIsInstance(result[1], str)


class TestEstimateMemoryUsage(unittest.TestCase):
    """Test suite for estimate_memory_usage() function."""
    
    def test_basic_calculation_4x(self):
        """Test memory estimation for 4x upscaling."""
        # Test with a 1000x1000 image, 4x scale
        width = 1000
        height = 1000
        scale = 4
        
        memory_gb = estimate_memory_usage(width, height, scale)
        
        # Verify the result is a float
        self.assertIsInstance(memory_gb, float)
        # Verify it's positive
        self.assertGreater(memory_gb, 0)
        # Verify it's in a reasonable range (should be in GB, not MB)
        self.assertLess(memory_gb, 100)  # Should not be absurdly large
    
    def test_basic_calculation_2x(self):
        """Test memory estimation for 2x upscaling."""
        width = 1000
        height = 1000
        scale = 2
        
        memory_gb = estimate_memory_usage(width, height, scale)
        
        self.assertIsInstance(memory_gb, float)
        self.assertGreater(memory_gb, 0)
    
    def test_larger_scale_uses_more_memory(self):
        """Test that 4x scale uses more memory than 2x scale."""
        width = 1000
        height = 1000
        
        memory_2x = estimate_memory_usage(width, height, 2)
        memory_4x = estimate_memory_usage(width, height, 4)
        
        self.assertGreater(memory_4x, memory_2x)
    
    def test_larger_images_use_more_memory(self):
        """Test that larger images use more memory than smaller ones."""
        scale = 4
        
        memory_small = estimate_memory_usage(500, 500, scale)
        memory_large = estimate_memory_usage(2000, 2000, scale)
        
        self.assertGreater(memory_large, memory_small)
    
    def test_specific_calculation(self):
        """Test specific memory calculation to verify formula."""
        width = 100
        height = 100
        scale = 4
        
        # Calculate expected values using binary units (GiB)
        input_bytes = width * height * 3 * 4
        output_bytes = (width * scale) * (height * scale) * 3 * 4
        intermediate_bytes = input_bytes * 8
        total_bytes = input_bytes + output_bytes + intermediate_bytes
        expected_gb = total_bytes / (1024 ** 3)  # Convert to GiB
        
        actual_gb = estimate_memory_usage(width, height, scale)
        
        self.assertAlmostEqual(actual_gb, expected_gb, places=6)
    
    def test_small_image(self):
        """Test memory estimation for very small image."""
        memory = estimate_memory_usage(10, 10, 4)
        self.assertGreater(memory, 0)
        self.assertLess(memory, 1)  # Should be less than 1GB for tiny image
    
    def test_large_image(self):
        """Test memory estimation for large image."""
        memory = estimate_memory_usage(4000, 4000, 4)
        self.assertGreater(memory, 1)  # Should be more than 1GB for large image


class TestUpscaleImage(unittest.TestCase):
    """Test suite for upscale_image() convenience function."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a small test image
        self.test_image = Image.new('RGB', (100, 100), color='red')
        self.test_alpha = Image.new('L', (100, 100), color=128)
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_basic_upscale(self, mock_upscaler_class):
        """Test basic upscaling without alpha channel."""
        # Create mock upscaler instance
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        # Mock the upscale method to return a larger image
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        # Call upscale_image
        result_img, result_alpha = upscale_image(self.test_image, scale=4)
        
        # Verify ImageUpscaler was instantiated with correct defaults
        mock_upscaler_class.assert_called_once_with(
            scale=4,
            model_name='RealESRGAN_x4plus',
            gpu_id=None
        )
        
        # Verify load_model was called
        mock_upscaler.load_model.assert_called_once()
        
        # Verify upscale was called with the image and no alpha
        mock_upscaler.upscale.assert_called_once_with(self.test_image, None)
        
        # Verify results
        self.assertEqual(result_img, upscaled_img)
        self.assertIsNone(result_alpha)
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_upscale_with_alpha(self, mock_upscaler_class):
        """Test upscaling with alpha channel."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        upscaled_alpha = Image.new('L', (400, 400), color=128)
        mock_upscaler.upscale.return_value = (upscaled_img, upscaled_alpha)
        
        result_img, result_alpha = upscale_image(
            self.test_image,
            scale=4,
            alpha=self.test_alpha
        )
        
        mock_upscaler.upscale.assert_called_once_with(self.test_image, self.test_alpha)
        self.assertEqual(result_img, upscaled_img)
        self.assertEqual(result_alpha, upscaled_alpha)
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_scale_2x(self, mock_upscaler_class):
        """Test upscaling with 2x scale factor."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (200, 200), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        upscale_image(self.test_image, scale=2)
        
        mock_upscaler_class.assert_called_once_with(
            scale=2,
            model_name='RealESRGAN_x4plus',
            gpu_id=None
        )
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_custom_model_name(self, mock_upscaler_class):
        """Test upscaling with custom model name."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        upscale_image(
            self.test_image,
            scale=4,
            model_name='RealESRNet_x4plus'
        )
        
        mock_upscaler_class.assert_called_once_with(
            scale=4,
            model_name='RealESRNet_x4plus',
            gpu_id=None
        )
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_custom_gpu_id(self, mock_upscaler_class):
        """Test upscaling with custom GPU ID."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        # Test with GPU ID 0
        upscale_image(self.test_image, gpu_id=0)
        
        mock_upscaler_class.assert_called_once_with(
            scale=4,
            model_name='RealESRGAN_x4plus',
            gpu_id=0
        )
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_cpu_mode(self, mock_upscaler_class):
        """Test upscaling with CPU mode (gpu_id=-1)."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        upscale_image(self.test_image, gpu_id=-1)
        
        mock_upscaler_class.assert_called_once_with(
            scale=4,
            model_name='RealESRGAN_x4plus',
            gpu_id=-1
        )
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_all_parameters(self, mock_upscaler_class):
        """Test upscaling with all parameters specified."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (200, 200), color='blue')
        upscaled_alpha = Image.new('L', (200, 200), color=255)
        mock_upscaler.upscale.return_value = (upscaled_img, upscaled_alpha)
        
        result_img, result_alpha = upscale_image(
            img=self.test_image,
            scale=2,
            alpha=self.test_alpha,
            model_name='RealESRGAN_x2plus',
            gpu_id=1
        )
        
        mock_upscaler_class.assert_called_once_with(
            scale=2,
            model_name='RealESRGAN_x2plus',
            gpu_id=1
        )
        mock_upscaler.load_model.assert_called_once()
        mock_upscaler.upscale.assert_called_once_with(self.test_image, self.test_alpha)
        
        self.assertEqual(result_img, upscaled_img)
        self.assertEqual(result_alpha, upscaled_alpha)
    
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_return_type(self, mock_upscaler_class):
        """Test that upscale_image returns a tuple of (Image, Optional[Image])."""
        mock_upscaler = Mock()
        mock_upscaler_class.return_value = mock_upscaler
        
        upscaled_img = Image.new('RGB', (400, 400), color='red')
        mock_upscaler.upscale.return_value = (upscaled_img, None)
        
        result = upscale_image(self.test_image)
        
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], Image.Image)
        # result[1] can be None or Image.Image


class TestUtilsIntegration(unittest.TestCase):
    """Integration tests for utils module."""
    
    def test_imports(self):
        """Test that all expected functions can be imported."""
        from upscale_tools.utils import check_dependencies, estimate_memory_usage, upscale_image
        
        self.assertTrue(callable(check_dependencies))
        self.assertTrue(callable(estimate_memory_usage))
        self.assertTrue(callable(upscale_image))
    
    def test_memory_estimation_scales_correctly(self):
        """Integration test: memory estimation should scale proportionally."""
        # Double the dimensions should increase memory by ~4x for input,
        # but output scales by 16x for 4x upscaling
        base_memory = estimate_memory_usage(100, 100, 4)
        double_memory = estimate_memory_usage(200, 200, 4)
        
        # The memory should increase, but not by a simple factor
        # due to the combination of input and output scaling
        self.assertGreater(double_memory, base_memory)
        self.assertLess(double_memory, base_memory * 10)  # Sanity check


if __name__ == '__main__':
    unittest.main()
