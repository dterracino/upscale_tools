"""
Unit tests for upscaler.py module.

This test suite provides complete coverage of the upscaler module, including:
- ImageUpscaler.__init__(): Initialization and device selection
- ImageUpscaler.load_model(): Model loading and configuration
- ImageUpscaler.upscale(): Image upscaling with AI
- ImageUpscaler.get_device_info(): Device information

Tests use mocking to avoid requiring actual ML dependencies (torch, realesrgan, etc.)
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, call
from PIL import Image
import numpy as np
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Mock the heavy ML dependencies before importing upscaler
# This prevents ImportError and allows us to test the logic
mock_torch = MagicMock()
mock_realesrgan = MagicMock()
mock_basicsr = MagicMock()

sys.modules['torch'] = mock_torch
sys.modules['realesrgan'] = mock_realesrgan
sys.modules['basicsr'] = mock_basicsr
sys.modules['basicsr.archs'] = MagicMock()
sys.modules['basicsr.archs.rrdbnet_arch'] = MagicMock()

# Now import and reload upscaler to pick up the mocked dependencies
import upscale_tools.upscaler
import importlib
importlib.reload(upscale_tools.upscaler)


class TestImageUpscalerInit(unittest.TestCase):
    """Test suite for ImageUpscaler.__init__() method."""
    
    def setUp(self):
        """Reset mocks before each test."""
        mock_torch.reset_mock()
        mock_torch.cuda.is_available = MagicMock(return_value=False)
        mock_torch.device = MagicMock(return_value=Mock(type='cpu', index=None))
    
    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler()
        
        self.assertEqual(upscaler.scale, 4)
        self.assertEqual(upscaler.model_name, 'RealESRGAN_x4plus')
        self.assertIsNone(upscaler.gpu_id)
        self.assertIsNone(upscaler.upsampler)
    
    def test_init_custom_scale(self):
        """Test initialization with custom scale."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler(scale=2)
        
        self.assertEqual(upscaler.scale, 2)
    
    def test_init_custom_model_name(self):
        """Test initialization with custom model name."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler(model_name='RealESRNet_x4plus')
        
        self.assertEqual(upscaler.model_name, 'RealESRNet_x4plus')
    
    def test_init_force_cpu(self):
        """Test initialization with forced CPU mode (gpu_id=-1)."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_device = Mock(type='cpu', index=None)
        mock_torch.device.return_value = mock_device
        
        upscaler = ImageUpscaler(gpu_id=-1)
        
        self.assertEqual(upscaler.gpu_id, -1)
        mock_torch.device.assert_called_with('cpu')
    
    def test_init_specific_gpu(self):
        """Test initialization with specific GPU ID."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_device = Mock(type='cuda', index=1)
        mock_torch.device.return_value = mock_device
        
        upscaler = ImageUpscaler(gpu_id=1)
        
        self.assertEqual(upscaler.gpu_id, 1)
        mock_torch.device.assert_called_with('cuda:1')
    
    def test_init_auto_detect_gpu_available(self):
        """Test initialization with auto-detect when GPU is available."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_torch.cuda.is_available.return_value = True
        
        upscaler = ImageUpscaler(gpu_id=None)
        
        self.assertIsNone(upscaler.gpu_id)
        mock_torch.cuda.is_available.assert_called()
    
    def test_init_auto_detect_gpu_unavailable(self):
        """Test initialization with auto-detect when GPU is unavailable."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_torch.cuda.is_available.return_value = False
        
        upscaler = ImageUpscaler(gpu_id=None)
        
        mock_torch.cuda.is_available.assert_called()
    
    @patch('upscale_tools.upscaler.DEPENDENCIES_AVAILABLE', False)
    @patch('upscale_tools.upscaler.MISSING_PACKAGE', 'test error message')
    def test_init_missing_dependencies(self):
        """Test that ImportError is raised when dependencies are missing."""
        from upscale_tools.upscaler import ImageUpscaler
        
        with self.assertRaises(ImportError) as context:
            ImageUpscaler()
        
        error_msg = str(context.exception)
        self.assertIn("AI upscaling dependencies not installed", error_msg)
        self.assertIn("test error message", error_msg)
        self.assertIn("pip install", error_msg)
    
    def test_init_all_parameters(self):
        """Test initialization with all parameters specified."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler(scale=2, model_name='RealESRGAN_x2plus', gpu_id=2)
        
        self.assertEqual(upscaler.scale, 2)
        self.assertEqual(upscaler.model_name, 'RealESRGAN_x2plus')
        self.assertEqual(upscaler.gpu_id, 2)


class TestImageUpscalerLoadModel(unittest.TestCase):
    """Test suite for ImageUpscaler.load_model() method."""
    
    def setUp(self):
        """Reset mocks before each test."""
        mock_torch.reset_mock()
        mock_torch.cuda.is_available = MagicMock(return_value=False)
        mock_torch.device = MagicMock(return_value=Mock(type='cpu', index=None))
    
    def test_load_model_x4plus(self):
        """Test loading RealESRGAN_x4plus model."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_model = Mock()
            mock_rrdbnet.return_value = mock_model
            
            mock_upsampler_obj = Mock()
            mock_realesrganer.return_value = mock_upsampler_obj
            
            upscaler = ImageUpscaler(model_name='RealESRGAN_x4plus')
            upscaler.load_model()
            
            # Verify RRDBNet was created with correct parameters for x4plus
            mock_rrdbnet.assert_called_once_with(
                num_in_ch=3, num_out_ch=3, num_feat=64, 
                num_block=23, num_grow_ch=32, scale=4
            )
            
            # Verify RealESRGANer was created with correct parameters
            mock_realesrganer.assert_called_once()
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertEqual(call_kwargs['scale'], 4)
            self.assertIn('RealESRGAN_x4plus.pth', call_kwargs['model_path'])
            
            # Verify upsampler was set
            self.assertEqual(upscaler.upsampler, mock_upsampler_obj)
    
    def test_load_model_x2plus(self):
        """Test loading RealESRGAN_x2plus model."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_realesrganer.return_value = Mock()
            
            upscaler = ImageUpscaler(model_name='RealESRGAN_x2plus')
            upscaler.load_model()
            
            # Verify RRDBNet was created with scale=2
            mock_rrdbnet.assert_called_once_with(
                num_in_ch=3, num_out_ch=3, num_feat=64, 
                num_block=23, num_grow_ch=32, scale=2
            )
            
            # Verify RealESRGANer was created with netscale=2
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertEqual(call_kwargs['scale'], 2)
            self.assertIn('RealESRGAN_x2plus.pth', call_kwargs['model_path'])
    
    def test_load_model_realesrnet(self):
        """Test loading RealESRNet_x4plus model."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_realesrganer.return_value = Mock()
            
            upscaler = ImageUpscaler(model_name='RealESRNet_x4plus')
            upscaler.load_model()
            
            # Verify correct URL is used for RealESRNet
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertIn('RealESRNet_x4plus.pth', call_kwargs['model_path'])
    
    def test_load_model_unknown_model(self):
        """Test that ValueError is raised for unknown model."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler(model_name='UnknownModel')
        
        with self.assertRaises(ValueError) as context:
            upscaler.load_model()
        
        self.assertIn("Unknown model", str(context.exception))
        self.assertIn("UnknownModel", str(context.exception))
    
    def test_load_model_with_custom_path(self):
        """Test loading model with custom model path."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        from pathlib import Path
        
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_realesrganer.return_value = Mock()
            
            upscaler = ImageUpscaler(model_name='RealESRGAN_x4plus')
            custom_path = Path('/custom/path/to/model.pth')
            upscaler.load_model(model_path=custom_path)
            
            # Verify custom path is used
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertEqual(call_kwargs['model_path'], str(custom_path))
    
    def test_load_model_upsampler_configuration(self):
        """Test that upsampler is configured correctly."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_realesrganer.return_value = Mock()
            
            upscaler = ImageUpscaler()
            upscaler.load_model()
            
            # Verify all upsampler configuration parameters
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertEqual(call_kwargs['tile'], 0)
            self.assertEqual(call_kwargs['tile_pad'], 10)
            self.assertEqual(call_kwargs['pre_pad'], 0)
            self.assertEqual(call_kwargs['half'], False)


class TestImageUpscalerUpscale(unittest.TestCase):
    """Test suite for ImageUpscaler.upscale() method."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a small test image
        self.test_image = Image.new('RGB', (100, 100), color=(255, 0, 0))
        self.test_alpha = Image.new('L', (100, 100), color=128)
        
        # Reset mocks
        mock_torch.reset_mock()
        mock_torch.cuda.is_available = MagicMock(return_value=False)
        mock_torch.device = MagicMock(return_value=Mock(type='cpu', index=None))
    
    def test_upscale_basic(self):
        """Test basic upscaling without alpha channel."""
        from upscale_tools.upscaler import ImageUpscaler
        
        # Create mock upsampler
        mock_upsampler = Mock()
        output_bgr = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        mock_upsampler.enhance.return_value = (output_bgr, None)
        
        upscaler = ImageUpscaler(scale=4)
        upscaler.upsampler = mock_upsampler
        
        result_img, result_alpha = upscaler.upscale(self.test_image)
        
        # Verify enhance was called with scale
        mock_upsampler.enhance.assert_called_once()
        call_kwargs = mock_upsampler.enhance.call_args[1]
        self.assertEqual(call_kwargs['outscale'], 4)
        
        # Verify result is an Image
        self.assertIsInstance(result_img, Image.Image)
        self.assertIsNone(result_alpha)
    
    def test_upscale_with_alpha(self):
        """Test upscaling with alpha channel."""
        from upscale_tools.upscaler import ImageUpscaler
        
        # Create mock upsampler
        mock_upsampler = Mock()
        output_bgr = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        mock_upsampler.enhance.return_value = (output_bgr, None)
        
        upscaler = ImageUpscaler(scale=4)
        upscaler.upsampler = mock_upsampler
        
        result_img, result_alpha = upscaler.upscale(self.test_image, self.test_alpha)
        
        # Verify alpha was resized
        self.assertIsNotNone(result_alpha)
        self.assertIsInstance(result_alpha, Image.Image)
        # Alpha should be resized to match the upscaled image size
        self.assertEqual(result_alpha.size, result_img.size)
    
    def test_upscale_model_not_loaded(self):
        """Test that RuntimeError is raised when model is not loaded."""
        from upscale_tools.upscaler import ImageUpscaler
        
        upscaler = ImageUpscaler()
        # Don't load model
        
        with self.assertRaises(RuntimeError) as context:
            upscaler.upscale(self.test_image)
        
        self.assertIn("Model not loaded", str(context.exception))
        self.assertIn("load_model()", str(context.exception))
    
    def test_upscale_out_of_memory_error(self):
        """Test handling of GPU out of memory error."""
        from upscale_tools.upscaler import ImageUpscaler
        
        # Create mock upsampler that raises out of memory error
        mock_upsampler = Mock()
        mock_upsampler.enhance.side_effect = RuntimeError("CUDA out of memory")
        
        upscaler = ImageUpscaler(scale=4)
        upscaler.upsampler = mock_upsampler
        
        with self.assertRaises(RuntimeError) as context:
            upscaler.upscale(self.test_image)
        
        error_msg = str(context.exception)
        self.assertIn("GPU out of memory", error_msg)
        self.assertIn("--scale 2x", error_msg)
        self.assertIn("--gpu-id -1", error_msg)
    
    def test_upscale_other_runtime_error(self):
        """Test that other RuntimeErrors are re-raised."""
        from upscale_tools.upscaler import ImageUpscaler
        
        # Create mock upsampler that raises a different error
        mock_upsampler = Mock()
        mock_upsampler.enhance.side_effect = RuntimeError("Some other error")
        
        upscaler = ImageUpscaler(scale=4)
        upscaler.upsampler = mock_upsampler
        
        with self.assertRaises(RuntimeError) as context:
            upscaler.upscale(self.test_image)
        
        # Should be the original error, not wrapped
        self.assertEqual(str(context.exception), "Some other error")


class TestImageUpscalerGetDeviceInfo(unittest.TestCase):
    """Test suite for ImageUpscaler.get_device_info() method."""
    
    def setUp(self):
        """Reset mocks before each test."""
        mock_torch.reset_mock()
        mock_torch.cuda.is_available = MagicMock(return_value=False)
        mock_torch.device = MagicMock(return_value=Mock(type='cpu', index=None))
    
    def test_get_device_info_cpu(self):
        """Test get_device_info for CPU."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_device = Mock(type='cpu', index=None)
        mock_torch.device.return_value = mock_device
        
        upscaler = ImageUpscaler(gpu_id=-1)
        device_info = upscaler.get_device_info()
        
        self.assertIn("CPU", device_info)
        self.assertIn("slow", device_info.lower())
    
    def test_get_device_info_gpu(self):
        """Test get_device_info for GPU."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_device = Mock(type='cuda', index=0)
        mock_torch.device.return_value = mock_device
        mock_torch.cuda.get_device_name.return_value = "NVIDIA GeForce RTX 3080"
        
        # Mock device properties
        mock_properties = Mock()
        mock_properties.total_memory = 10 * 1e9  # 10 GB
        mock_torch.cuda.get_device_properties.return_value = mock_properties
        
        upscaler = ImageUpscaler(gpu_id=0)
        device_info = upscaler.get_device_info()
        
        self.assertIn("GPU", device_info)
        self.assertIn("NVIDIA GeForce RTX 3080", device_info)
        self.assertIn("10.0GB", device_info)
    
    def test_get_device_info_gpu_default_index(self):
        """Test get_device_info for GPU with default index."""
        from upscale_tools.upscaler import ImageUpscaler
        
        mock_device = Mock(type='cuda', index=None)
        mock_torch.device.return_value = mock_device
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_name.return_value = "Test GPU"
        
        mock_properties = Mock()
        mock_properties.total_memory = 8 * 1e9
        mock_torch.cuda.get_device_properties.return_value = mock_properties
        
        upscaler = ImageUpscaler()
        device_info = upscaler.get_device_info()
        
        # When index is None, should use 0
        self.assertIn("GPU", device_info)
        self.assertIn("Test GPU", device_info)


class TestImageUpscalerIntegration(unittest.TestCase):
    """Integration tests for ImageUpscaler class."""
    
    def setUp(self):
        """Reset mocks before each test."""
        mock_torch.reset_mock()
        mock_torch.cuda.is_available = MagicMock(return_value=False)
        mock_torch.device = MagicMock(return_value=Mock(type='cpu', index=None))
    
    def test_imports(self):
        """Test that ImageUpscaler can be imported."""
        from upscale_tools.upscaler import ImageUpscaler
        
        self.assertTrue(callable(ImageUpscaler))
    
    def test_upscaler_workflow(self):
        """Test typical upscaler workflow: init -> load_model -> upscale."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        # Create upscaler
        upscaler = ImageUpscaler(scale=4, model_name='RealESRGAN_x4plus')
        
        # Verify initial state
        self.assertIsNone(upscaler.upsampler)
        self.assertEqual(upscaler.scale, 4)
        self.assertEqual(upscaler.model_name, 'RealESRGAN_x4plus')
        
        # Load model (with mocking)
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_upsampler = Mock()
            mock_realesrganer.return_value = mock_upsampler
            
            upscaler.load_model()
            
            # Verify model was loaded
            self.assertIsNotNone(upscaler.upsampler)
            self.assertEqual(upscaler.upsampler, mock_upsampler)
    
    def test_multiple_model_names(self):
        """Test that all documented model names work."""
        from upscale_tools.upscaler import ImageUpscaler
        
        model_names = ['RealESRGAN_x4plus', 'RealESRNet_x4plus', 'RealESRGAN_x2plus']
        
        for model_name in model_names:
            upscaler = ImageUpscaler(model_name=model_name)
            self.assertEqual(upscaler.model_name, model_name)
    
    def test_device_consistency(self):
        """Test that device is consistently used throughout the workflow."""
        from upscale_tools.upscaler import ImageUpscaler
        from upscale_tools import upscaler as upscaler_module
        
        mock_device = Mock(type='cuda', index=1)
        mock_torch.device.return_value = mock_device
        
        upscaler = ImageUpscaler(gpu_id=1)
        
        # Device should be set during init
        self.assertEqual(upscaler.device, mock_device)
        
        # Device should be passed to RealESRGANer during load_model
        with patch.object(upscaler_module, 'RRDBNet') as mock_rrdbnet, \
             patch.object(upscaler_module, 'RealESRGANer') as mock_realesrganer:
            
            mock_rrdbnet.return_value = Mock()
            mock_realesrganer.return_value = Mock()
            
            upscaler.load_model()
            
            call_kwargs = mock_realesrganer.call_args[1]
            self.assertEqual(call_kwargs['device'], mock_device)


if __name__ == '__main__':
    unittest.main()
