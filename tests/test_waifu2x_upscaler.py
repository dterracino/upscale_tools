"""
Unit tests for waifu2x_upscaler.py

These tests mock the waifu2x_ncnn_vulkan dependency to avoid requiring installation.
"""

import unittest
from unittest.mock import MagicMock, patch, call
from PIL import Image
import numpy as np
import sys

# Pre-mock the waifu2x module to avoid import errors
sys.modules['waifu2x'] = MagicMock()


class TestWaifu2xUpscalerInit(unittest.TestCase):
    """Test Waifu2xUpscaler initialization."""
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_defaults(self):
        """Test initialization with default parameters."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler()
        
        self.assertEqual(upscaler.scale, 2)
        self.assertEqual(upscaler.noise, 0)
        self.assertEqual(upscaler.gpu_id, 0)
        self.assertEqual(upscaler.tta_mode, False)
        self.assertIsNone(upscaler.upsampler)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_custom_scale(self):
        """Test initialization with custom scale."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(scale=4)
        self.assertEqual(upscaler.scale, 4)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_custom_noise(self):
        """Test initialization with custom noise level."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(noise=2)
        self.assertEqual(upscaler.noise, 2)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_cpu_mode(self):
        """Test initialization with CPU mode."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(gpu_id=-1)
        self.assertEqual(upscaler.gpu_id, -1)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_tta_mode(self):
        """Test initialization with TTA mode enabled."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(tta_mode=True)
        self.assertEqual(upscaler.tta_mode, True)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_invalid_scale(self):
        """Test that invalid scale raises ValueError."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        with self.assertRaises(ValueError) as ctx:
            Waifu2xUpscaler(scale=3)
        self.assertIn("Scale must be", str(ctx.exception))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_invalid_noise(self):
        """Test that invalid noise level raises ValueError."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        with self.assertRaises(ValueError) as ctx:
            Waifu2xUpscaler(noise=-1)
        self.assertIn("Noise must be", str(ctx.exception))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', False)
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_ERROR', 'No module named waifu2x')
    def test_init_missing_dependencies(self):
        """Test that ImportError is raised when dependencies are missing."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        with self.assertRaises(ImportError) as ctx:
            Waifu2xUpscaler()
        self.assertIn("Waifu2x dependencies not available", str(ctx.exception))
        self.assertIn("pip install waifu2x-python", str(ctx.exception))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_init_all_params(self):
        """Test initialization with all parameters."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(scale=4, noise=3, gpu_id=1, tta_mode=True)
        self.assertEqual(upscaler.scale, 4)
        self.assertEqual(upscaler.noise, 3)
        self.assertEqual(upscaler.gpu_id, 1)
        self.assertEqual(upscaler.tta_mode, True)


class TestWaifu2xUpscalerLoadModel(unittest.TestCase):
    """Test Waifu2xUpscaler.load_model()."""
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    def test_load_model(self):
        """Test basic model loading."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        mock_instance = MagicMock()
        mock_waifu2x_class.return_value = mock_instance
        
        upscaler = Waifu2xUpscaler(scale=2, noise=-1, gpu_id=0)
        upscaler.load_model()
        
        # Verify Waifu2x was instantiated with correct params
        mock_waifu2x_class.assert_called_once_with(
            gpuid=0,
            scale=2,
            noise=-1,
            tta_mode=False
        )
        self.assertEqual(upscaler.upsampler, mock_instance)
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_load_model_cpu(self, mock_waifu2x_class):
        """Test model loading in CPU mode."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(gpu_id=-1)
        upscaler.load_model()
        
        mock_waifu2x_class.assert_called_once_with(
            gpuid=-1,
            scale=2,
            noise=-1,
            tta_mode=False
        )
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_load_model_tta(self, mock_waifu2x_class):
        """Test model loading with TTA mode."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(tta_mode=True)
        upscaler.load_model()
        
        mock_waifu2x_class.assert_called_once_with(
            gpuid=0,
            scale=2,
            noise=-1,
            tta_mode=True
        )


class TestWaifu2xUpscalerUpscale(unittest.TestCase):
    """Test Waifu2xUpscaler.upscale()."""
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_upscale_basic(self, mock_waifu2x_class):
        """Test basic upscaling without alpha channel."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        # Create test input image
        input_img = Image.new('RGB', (100, 100), color='red')
        
        # Mock Waifu2x instance
        mock_instance = MagicMock()
        mock_waifu2x_class.return_value = mock_instance
        
        # Mock process method to return upscaled array
        output_array = np.zeros((200, 200, 3), dtype=np.uint8)
        mock_instance.process.return_value = output_array
        
        # Test
        upscaler = Waifu2xUpscaler(scale=2)
        upscaler.load_model()
        result, result_alpha = upscaler.upscale(input_img, None)
        
        # Verify
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.size, (200, 200))
        self.assertIsNone(result_alpha)
        mock_instance.process.assert_called_once()
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_upscale_with_alpha(self, mock_waifu2x_class):
        """Test upscaling with alpha channel."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        input_img = Image.new('RGB', (100, 100), color='red')
        alpha_channel = Image.new('L', (100, 100), color=128)
        
        mock_instance = MagicMock()
        mock_waifu2x_class.return_value = mock_instance
        output_array = np.zeros((200, 200, 3), dtype=np.uint8)
        mock_instance.process.return_value = output_array
        
        upscaler = Waifu2xUpscaler(scale=2)
        upscaler.load_model()
        result, result_alpha = upscaler.upscale(input_img, alpha_channel)
        
        # Verify alpha was upscaled using Lanczos
        self.assertIsNotNone(result_alpha)
        self.assertEqual(result_alpha.size, (200, 200))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_upscale_model_not_loaded(self, mock_waifu2x_class):
        """Test that RuntimeError is raised if model not loaded."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        input_img = Image.new('RGB', (100, 100))
        upscaler = Waifu2xUpscaler(scale=2)
        # Don't call load_model()
        
        with self.assertRaises(RuntimeError) as ctx:
            upscaler.upscale(input_img)
        self.assertIn("Model not loaded", str(ctx.exception))
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_upscale_out_of_memory(self, mock_waifu2x_class):
        """Test helpful error message for GPU out of memory."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        input_img = Image.new('RGB', (100, 100))
        
        mock_instance = MagicMock()
        mock_waifu2x_class.return_value = mock_instance
        mock_instance.process.side_effect = RuntimeError("vkAllocateMemory failed")
        
        upscaler = Waifu2xUpscaler(scale=2)
        upscaler.load_model()
        
        with self.assertRaises(RuntimeError) as ctx:
            upscaler.upscale(input_img)
        self.assertIn("GPU out of memory", str(ctx.exception))
        self.assertIn("Using CPU mode", str(ctx.exception))


class TestWaifu2xUpscalerGetDeviceInfo(unittest.TestCase):
    """Test Waifu2xUpscaler.get_device_info()."""
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_get_device_info_gpu(self, mock_waifu2x):
        """Test device info for GPU mode."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(gpu_id=0)
        info = upscaler.get_device_info()
        
        self.assertEqual(info, "GPU 0 (Vulkan)")
    
    @patch('upscale_tools.waifu2x_upscaler.WAIFU2X_AVAILABLE', True)
    @patch('upscale_tools.waifu2x_upscaler.Waifu2x')
    def test_get_device_info_cpu(self, mock_waifu2x):
        """Test device info for CPU mode."""
        from upscale_tools.waifu2x_upscaler import Waifu2xUpscaler
        
        upscaler = Waifu2xUpscaler(gpu_id=-1)
        info = upscaler.get_device_info()
        
        self.assertEqual(info, "CPU")


if __name__ == '__main__':
    unittest.main()
