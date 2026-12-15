"""
Unit tests for bg_remove.py

These tests mock the rembg dependency to avoid requiring installation.
"""

import unittest
from unittest.mock import MagicMock, patch, call
from PIL import Image
import numpy as np
import sys

# Pre-mock the rembg module to avoid import errors
sys.modules['rembg'] = MagicMock()


class TestBackgroundRemoverInit(unittest.TestCase):
    """Test BackgroundRemover initialization."""
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_defaults(self):
        """Test initialization with default parameters."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover()
        
        self.assertEqual(remover.model_name, 'u2net')
        self.assertEqual(remover.alpha_matting, False)
        self.assertEqual(remover.alpha_matting_foreground_threshold, 240)
        self.assertEqual(remover.alpha_matting_background_threshold, 10)
        self.assertEqual(remover.alpha_matting_erode_size, 10)
        self.assertIsNone(remover.session)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_custom_model(self):
        """Test initialization with custom model."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover(model_name='u2netp')
        self.assertEqual(remover.model_name, 'u2netp')
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_with_alpha_matting(self):
        """Test initialization with alpha matting enabled."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover(alpha_matting=True)
        self.assertEqual(remover.alpha_matting, True)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_custom_alpha_params(self):
        """Test initialization with custom alpha matting parameters."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover(
            alpha_matting=True,
            alpha_matting_foreground_threshold=250,
            alpha_matting_background_threshold=5,
            alpha_matting_erode_size=15
        )
        self.assertEqual(remover.alpha_matting_foreground_threshold, 250)
        self.assertEqual(remover.alpha_matting_background_threshold, 5)
        self.assertEqual(remover.alpha_matting_erode_size, 15)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_human_seg_model(self):
        """Test initialization with human segmentation model."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover(model_name='u2net_human_seg')
        self.assertEqual(remover.model_name, 'u2net_human_seg')
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_anime_model(self):
        """Test initialization with anime model."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        remover = BackgroundRemover(model_name='isnet-anime')
        self.assertEqual(remover.model_name, 'isnet-anime')
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_init_invalid_model(self):
        """Test that invalid model name raises ValueError."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        with self.assertRaises(ValueError) as ctx:
            BackgroundRemover(model_name='invalid_model')
        self.assertIn("Unknown model", str(ctx.exception))
        self.assertIn("u2net", str(ctx.exception))
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', False)
    @patch('upscale_tools.bg_remove.REMBG_ERROR', 'No module named rembg')
    def test_init_missing_dependencies(self):
        """Test that ImportError is raised when dependencies are missing."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        with self.assertRaises(ImportError) as ctx:
            BackgroundRemover()
        self.assertIn("Background removal dependencies not available", str(ctx.exception))
        self.assertIn("pip install rembg", str(ctx.exception))


class TestBackgroundRemoverLoadModel(unittest.TestCase):
    """Test BackgroundRemover model loading."""

    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.new_session')
    def test_windows_preloads_libraries_before_starting_a_cuda_session(self, mock_new_session):
        from upscale_tools.bg_remove import BackgroundRemover

        for cuda in (True, False):
            with self.subTest(cuda=cuda):
                mocks = MagicMock()
                mocks.attach_mock(mock_new_session, 'new_session')
                mock_new_session.reset_mock()
                mocks.ort.get_available_providers.return_value = (
                    ['CUDAExecutionProvider', 'CPUExecutionProvider'] if cuda else ['CPUExecutionProvider']
                )
                with patch.dict(sys.modules, {'onnxruntime': mocks.ort}), patch.object(sys, 'platform', 'win32'):
                    BackgroundRemover('u2netp').load_model()
                expected = [call.ort.get_available_providers()]
                if cuda:
                    expected.append(call.ort.preload_dlls())
                self.assertEqual(mocks.mock_calls, [*expected, call.new_session('u2netp')])
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.new_session')
    def test_load_model_success(self, mock_new_session):
        """Test successful model loading."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        
        remover = BackgroundRemover(model_name='u2net')
        remover.load_model()
        
        mock_new_session.assert_called_once_with('u2net')
        self.assertEqual(remover.session, mock_session)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.new_session')
    def test_load_model_different_models(self, mock_new_session):
        """Test loading different model types."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        models = ['u2net', 'u2netp', 'u2net_human_seg', 'isnet-anime']
        
        for model in models:
            mock_new_session.reset_mock()
            remover = BackgroundRemover(model_name=model)
            remover.load_model()
            mock_new_session.assert_called_once_with(model)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.new_session')
    def test_load_model_already_loaded(self, mock_new_session):
        """Test that load_model can be called multiple times""" 
        from upscale_tools.bg_remove import BackgroundRemover
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        
        remover = BackgroundRemover()
        remover.load_model()
        
        # Call load_model again
        mock_new_session.reset_mock()
        remover.load_model()
        
        # This creates a new session (not cached in current implementation)
        mock_new_session.assert_called_once()


class TestBackgroundRemoverRemoveBackground(unittest.TestCase):
    """Test BackgroundRemover remove_background method."""
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_remove_background_rgb_image(self, mock_new_session, mock_rembg_remove):
        """Test background removal on RGB image."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        # Create test RGB image
        test_img = Image.new('RGB', (100, 100), color='red')
        
        # Create mock output (RGBA image)
        mock_output = Image.new('RGBA', (100, 100))
        mock_output.putalpha(128)  # Add some alpha
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        mock_rembg_remove.return_value = mock_output
        
        remover = BackgroundRemover()
        remover.load_model()  # Load model before remove_background
        result_img, result_alpha = remover.remove_background(test_img)
        
        # Should have called remove with the image and session
        mock_rembg_remove.assert_called_once()
        
        # Result should be RGBA
        self.assertEqual(result_img.mode, 'RGBA')
        self.assertIsNotNone(result_alpha)
        self.assertEqual(result_alpha.mode, 'L')
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_remove_background_with_existing_alpha(self, mock_new_session, mock_rembg_remove):
        """Test background removal on image that already has alpha channel."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        # Create test RGBA image with existing alpha
        test_img = Image.new('RGBA', (100, 100), color=(255, 0, 0, 128))
        
        # Create mock output
        mock_output = Image.new('RGBA', (100, 100))
        new_alpha = Image.new('L', (100, 100), 200)
        mock_output.putalpha(new_alpha)
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        mock_rembg_remove.return_value = mock_output
        
        remover = BackgroundRemover()
        remover.load_model()  # Load model before remove_background
        result_img, result_alpha = remover.remove_background(test_img)
        
        # Result should combine both alpha channels
        self.assertIsNotNone(result_alpha)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_remove_background_with_alpha_matting(self, mock_new_session, mock_rembg_remove):
        """Test background removal with alpha matting enabled."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        test_img = Image.new('RGB', (100, 100), color='red')
        mock_output = Image.new('RGBA', (100, 100))
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        mock_rembg_remove.return_value = mock_output
        
        remover = BackgroundRemover(alpha_matting=True)
        remover.load_model()  # Load model before remove_background
        remover.remove_background(test_img)
        
        # Verify alpha matting parameters were passed
        call_kwargs = mock_rembg_remove.call_args[1]
        self.assertTrue(call_kwargs.get('alpha_matting'))
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_remove_background_loads_model_if_needed(self, mock_new_session, mock_rembg_remove):
        """Test that remove_background raises error if model not loaded."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        test_img = Image.new('RGB', (100, 100))
        
        remover = BackgroundRemover()
        self.assertIsNone(remover.session)
        
        # Should raise RuntimeError since model not loaded
        with self.assertRaises(RuntimeError) as ctx:
            remover.remove_background(test_img)
        
        self.assertIn("Model not loaded", str(ctx.exception))


class TestRemoveBackgroundFunction(unittest.TestCase):
    """Test the remove_background convenience function."""
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.BackgroundRemover')
    def test_remove_background_default_params(self, mock_remover_class):
        """Test remove_background function with default parameters."""
        from upscale_tools.bg_remove import remove_background
        
        test_img = Image.new('RGB', (100, 100))
        mock_output = Image.new('RGBA', (100, 100))
        mock_alpha = Image.new('L', (100, 100))
        
        mock_instance = MagicMock()
        mock_instance.remove_background.return_value = (mock_output, mock_alpha)
        mock_remover_class.return_value = mock_instance
        
        result_img, result_alpha = remove_background(test_img)
        
        # Should create BackgroundRemover with defaults
        mock_remover_class.assert_called_once_with(
            model_name='u2net',
            alpha_matting=False
        )
        
        # Should load model and call remove_background
        mock_instance.load_model.assert_called_once()
        mock_instance.remove_background.assert_called_once_with(test_img)
        
        self.assertEqual(result_img, mock_output)
        self.assertEqual(result_alpha, mock_alpha)
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.BackgroundRemover')
    def test_remove_background_custom_model(self, mock_remover_class):
        """Test remove_background function with custom model."""
        from upscale_tools.bg_remove import remove_background
        
        test_img = Image.new('RGB', (100, 100))
        mock_output = Image.new('RGBA', (100, 100))
        mock_alpha = Image.new('L', (100, 100))
        
        mock_instance = MagicMock()
        mock_instance.remove_background.return_value = (mock_output, mock_alpha)
        mock_remover_class.return_value = mock_instance
        
        remove_background(test_img, model_name='isnet-anime')
        
        # Should use custom model
        mock_remover_class.assert_called_once()
        call_kwargs = mock_remover_class.call_args[1]
        self.assertEqual(call_kwargs['model_name'], 'isnet-anime')
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.BackgroundRemover')
    def test_remove_background_with_alpha_matting(self, mock_remover_class):
        """Test remove_background function with alpha matting."""
        from upscale_tools.bg_remove import remove_background
        
        test_img = Image.new('RGB', (100, 100))
        mock_output = Image.new('RGBA', (100, 100))
        mock_alpha = Image.new('L', (100, 100))
        
        mock_instance = MagicMock()
        mock_instance.remove_background.return_value = (mock_output, mock_alpha)
        mock_remover_class.return_value = mock_instance
        
        remove_background(
            test_img,
            model_name='u2net_human_seg',
            alpha_matting=True
        )
        
        # Should pass alpha matting param
        mock_remover_class.assert_called_once_with(
            model_name='u2net_human_seg',
            alpha_matting=True
        )
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.BackgroundRemover')
    def test_remove_background_with_existing_alpha(self, mock_remover_class):
        """Test remove_background function with RGBA input."""
        from upscale_tools.bg_remove import remove_background
        
        test_img = Image.new('RGBA', (100, 100))
        mock_output = Image.new('RGBA', (100, 100))
        mock_alpha = Image.new('L', (100, 100))
        
        mock_instance = MagicMock()
        mock_instance.remove_background.return_value = (mock_output, mock_alpha)
        mock_remover_class.return_value = mock_instance
        
        # Alpha is extracted from RGBA inside remove_background
        remove_background(test_img)
        
        # Should call with image (alpha extracted internally)
        mock_instance.remove_background.assert_called_once_with(test_img)


class TestBackgroundRemoverEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_small_image(self, mock_new_session, mock_rembg_remove):
        """Test background removal on very small image."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        test_img = Image.new('RGB', (10, 10))
        mock_output = Image.new('RGBA', (10, 10))
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        mock_rembg_remove.return_value = mock_output
        
        remover = BackgroundRemover()
        remover.load_model()  # Load model before remove_background
        result_img, result_alpha = remover.remove_background(test_img)
        
        self.assertEqual(result_img.size, (10, 10))
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_large_image(self, mock_new_session, mock_rembg_remove):
        """Test background removal on large image."""
        from upscale_tools.bg_remove import BackgroundRemover
        
        test_img = Image.new('RGB', (4000, 4000))
        mock_output = Image.new('RGBA', (4000, 4000))
        
        mock_session = MagicMock()
        mock_new_session.return_value = mock_session
        mock_rembg_remove.return_value = mock_output
        
        remover = BackgroundRemover()
        remover.load_model()  # Load model before remove_background
        result_img, result_alpha = remover.remove_background(test_img)
        
        self.assertEqual(result_img.size, (4000, 4000))
    
    @patch('upscale_tools.bg_remove.REMBG_AVAILABLE', True)
    def test_all_supported_models(self):
        """Test that all supported models are valid."""
        from upscale_tools.bg_remove import BackgroundRemover
        from upscale_tools.constants import REMBG_MODELS
        
        for model in REMBG_MODELS:
            # Should not raise ValueError
            remover = BackgroundRemover(model_name=model)
            self.assertEqual(remover.model_name, model)


if __name__ == '__main__':
    unittest.main()
