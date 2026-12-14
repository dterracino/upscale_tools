"""
Unit tests for waifu2x_upscaler.py

Note: These tests use the actual waifu2x-ncnn-vulkan binary for real upscaling tests.
"""

import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np

from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler


class TestWaifu2xUpscalerInit(unittest.TestCase):
    """Test Waifu2xUpscaler initialization."""
    
    def test_init_defaults(self):
        """Test initialization with default parameters."""
        upscaler = Waifu2xUpscaler()
        
        self.assertEqual(upscaler.scale, 2)
        self.assertEqual(upscaler.noise, 0)
        self.assertEqual(upscaler.gpu_id, 0)
        self.assertEqual(upscaler.tta_mode, False)
        self.assertIsNone(upscaler.upsampler)
    
    def test_init_custom_scale(self):
        """Test initialization with custom scale."""
        upscaler = Waifu2xUpscaler(scale=4)
        self.assertEqual(upscaler.scale, 4)
    
    def test_init_custom_noise(self):
        """Test initialization with custom noise level."""
        upscaler = Waifu2xUpscaler(noise=2)
        self.assertEqual(upscaler.noise, 2)
    
    def test_init_cpu_mode(self):
        with self.assertRaisesRegex(ValueError, 'Waifu2x does not support CPU mode'):
            Waifu2xUpscaler(mode='cpu')

    def test_init_legacy_cpu_selector(self):
        with self.assertRaisesRegex(ValueError, 'Waifu2x does not support CPU mode'):
            Waifu2xUpscaler(gpu_id=-1)
    
    def test_init_tta_mode(self):
        """Test initialization with TTA mode enabled."""
        upscaler = Waifu2xUpscaler(tta_mode=True)
        self.assertEqual(upscaler.tta_mode, True)
    
    def test_init_invalid_scale(self):
        """Test that invalid scale raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            Waifu2xUpscaler(scale=3)
        self.assertIn("Scale must be", str(ctx.exception))
    
    def test_init_invalid_noise(self):
        """Test that invalid noise level raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            Waifu2xUpscaler(noise=-2)  # -2 is invalid (valid range is -1 to 3)
        self.assertIn("Noise must be", str(ctx.exception))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', False)
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_ERROR', 'No module named waifu2x_python')
    def test_init_missing_dependencies(self):
        """Test that ImportError is raised when dependencies are missing."""
        with self.assertRaises(ImportError) as ctx:
            Waifu2xUpscaler()
        self.assertIn("Waifu2x dependencies not installed", str(ctx.exception))
        self.assertIn("pip install waifu2x-python", str(ctx.exception))
    
    def test_init_all_params(self):
        """Test initialization with all parameters."""
        upscaler = Waifu2xUpscaler(scale=4, noise=3, gpu_id=1, tta_mode=True)
        self.assertEqual(upscaler.scale, 4)
        self.assertEqual(upscaler.noise, 3)
        self.assertEqual(upscaler.gpu_id, 1)
        self.assertEqual(upscaler.tta_mode, True)


class TestWaifu2xUpscalerLoadModel(unittest.TestCase):
    """Test Waifu2xUpscaler.load_model()."""

    @patch('upscale_tools.waifu2x_upscaler._vulkan_device_available', return_value=False)
    def test_auto_rejects_cpu_fallback_when_no_vulkan_gpu_exists(self, probe):
        upscaler = Waifu2xUpscaler(mode='auto')
        with self.assertRaisesRegex(ValueError, 'No Vulkan GPU is available. Waifu2x does not support CPU mode'):
            upscaler.load_model()

        probe.assert_called_once()
        self.assertIsNone(upscaler.upsampler)
    
    def test_load_model(self):
        """Test basic model loading."""
        upscaler = Waifu2xUpscaler(scale=2, noise=0, gpu_id=0)
        upscaler.load_model()
        
        # Verify model was loaded
        self.assertIsNotNone(upscaler.upsampler)
    
    @patch('upscale_tools.waifu2x_upscaler._vulkan_device_available', return_value=True)
    def test_load_model_auto_selects_gpu(self, probe):
        upscaler = Waifu2xUpscaler(mode='auto')
        upscaler.load_model()

        probe.assert_called_once()
        assert upscaler.upsampler is not None
        self.assertEqual(upscaler.upsampler.config.gpu_id, 0)
    
    def test_load_model_tta(self):
        """Test model loading with TTA mode."""
        upscaler = Waifu2xUpscaler(tta_mode=True, gpu_id=0)
        upscaler.load_model()
        
        # Verify model was loaded
        self.assertIsNotNone(upscaler.upsampler)


class TestWaifu2xUpscalerUpscale(unittest.TestCase):
    """Test Waifu2xUpscaler.upscale()."""

    def test_tta_is_passed_to_the_executable_at_4x(self):
        upscaler = Waifu2xUpscaler(scale=4, tta_mode=True)
        upscaler.load_model()
        runner = upscaler.upsampler
        assert runner is not None
        image = Image.new('RGB', (19, 17), 'red')
        with patch.object(runner, '_run_command', wraps=runner._run_command) as run:
            result, alpha = upscaler.upscale(image, Image.new('L', image.size, 125))

        self.assertIn('-x', run.call_args.args[0])
        self.assertEqual(result.size, (76, 68))
        assert alpha is not None
        self.assertEqual(alpha.size, result.size)
    
    def test_upscale_basic(self):
        """Test basic upscaling without alpha channel."""
        # Create small test image to keep test fast
        input_img = Image.new('RGB', (32, 32), color='red')
        
        upscaler = Waifu2xUpscaler(scale=2, gpu_id=0)
        upscaler.load_model()
        result, result_alpha = upscaler.upscale(input_img, None)
        
        # Verify
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.size, (64, 64))
        self.assertIsNone(result_alpha)
    
    def test_upscale_with_alpha(self):
        """Test upscaling with alpha channel."""
        input_img = Image.new('RGB', (32, 32), color='red')
        alpha_channel = Image.new('L', (32, 32), color=128)
        
        upscaler = Waifu2xUpscaler(scale=2, gpu_id=0)
        upscaler.load_model()
        result, result_alpha = upscaler.upscale(input_img, alpha_channel)
        
        # Verify alpha was upscaled using Lanczos
        self.assertIsNotNone(result_alpha)
        self.assertEqual(result_alpha.size, (64, 64))
    
    def test_upscale_model_not_loaded(self):
        """Test that RuntimeError is raise d if model not loaded."""
        input_img = Image.new('RGB', (100, 100))
        upscaler = Waifu2xUpscaler(scale=2)
        # Don't call load_model()
        
        with self.assertRaises(RuntimeError) as ctx:
            upscaler.upscale(input_img)
        self.assertIn("Model not loaded", str(ctx.exception))


class TestWaifu2xUpscalerGetDeviceInfo(unittest.TestCase):
    """Test Waifu2xUpscaler.get_device_info()."""
    
    def test_get_device_info_gpu(self):
        """Test device info for GPU mode."""
        upscaler = Waifu2xUpscaler(gpu_id=0)
        info = upscaler.get_device_info()
        
        self.assertEqual(info, "GPU 0")
    
if __name__ == '__main__':
    unittest.main()
