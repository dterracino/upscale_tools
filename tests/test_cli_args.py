"""
Tests for CLI argument parsing.
"""

import unittest
from unittest.mock import patch
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from upscale_tools.cli import parse_args


class TestCLIArgumentParsing(unittest.TestCase):
    """Test CLI argument parsing."""

    def test_default_device_and_explicit_auto(self):
        for options in ([], ['--mode', 'gpu', '--gpu-id', 'auto']):
            with self.subTest(options=options), patch('sys.argv', ['prog', 'input.jpg', *options]):
                args = parse_args()
                self.assertEqual(args.mode, 'gpu' if options else 'auto')
                self.assertIsNone(args.gpu_id)

    def test_accepts_numeric_gpu_index(self):
        with patch('sys.argv', ['prog', 'input.jpg', '--mode', 'gpu', '--gpu-id', '1']):
            args = parse_args()
            self.assertEqual(args.gpu_id, 1)

    def test_rejects_legacy_negative_id_and_cpu_with_explicit_gpu(self):
        for options in (['--gpu-id', '-1'], ['--mode', 'cpu', '--gpu-id', '0']):
            with self.subTest(options=options), patch('sys.argv', ['prog', 'input.jpg', *options]):
                with self.assertRaises(SystemExit):
                    parse_args()
    
    def test_enhance_flag_default(self):
        """Test --enhance flag defaults to False."""
        with patch('sys.argv', ['prog', 'input.jpg']):
            args = parse_args()
            self.assertFalse(args.enhance)
    
    def test_enhance_flag_enabled(self):
        """Test --enhance flag can be enabled."""
        with patch('sys.argv', ['prog', 'input.jpg', '--enhance']):
            args = parse_args()
            self.assertTrue(args.enhance)
    
    def test_enhance_strength_default(self):
        """Test --enhance-strength defaults to 60."""
        with patch('sys.argv', ['prog', 'input.jpg']):
            args = parse_args()
            self.assertEqual(args.enhance_strength, 60)
    
    def test_enhance_strength_custom(self):
        """Test --enhance-strength accepts custom value."""
        with patch('sys.argv', ['prog', 'input.jpg', '--enhance-strength', '80']):
            args = parse_args()
            self.assertEqual(args.enhance_strength, 80)
    
    def test_backproj_default(self):
        """Test backproj defaults to True."""
        with patch('sys.argv', ['prog', 'input.jpg']):
            args = parse_args()
            self.assertTrue(args.backproj)
    
    def test_no_backproj_flag(self):
        """Test --no-backproj flag disables backprojection."""
        with patch('sys.argv', ['prog', 'input.jpg', '--no-backproj']):
            args = parse_args()
            self.assertFalse(args.backproj)
    
    def test_jpeg_quality_default(self):
        """Test --jpeg-quality defaults to 95."""
        with patch('sys.argv', ['prog', 'input.jpg']):
            args = parse_args()
            self.assertEqual(args.jpeg_quality, 95)
    
    def test_jpeg_quality_custom(self):
        """Test --jpeg-quality accepts custom value."""
        with patch('sys.argv', ['prog', 'input.jpg', '--jpeg-quality', '85']):
            args = parse_args()
            self.assertEqual(args.jpeg_quality, 85)
    
    def test_enhance_and_jpeg_quality_separate(self):
        """Test --enhance and --jpeg-quality are independent parameters."""
        with patch('sys.argv', ['prog', 'input.jpg', '--enhance', '--jpeg-quality', '90']):
            args = parse_args()
            self.assertTrue(args.enhance)
            self.assertEqual(args.jpeg_quality, 90)
    
    def test_all_quality_options_together(self):
        """Test all quality-related options work together."""
        with patch('sys.argv', ['prog', 'input.jpg', '--enhance', '--enhance-strength', '70', 
                                '--no-backproj', '--jpeg-quality', '88']):
            args = parse_args()
            self.assertTrue(args.enhance)
            self.assertEqual(args.enhance_strength, 70)
            self.assertFalse(args.backproj)
            self.assertEqual(args.jpeg_quality, 88)
    
    def test_input_required(self):
        """Test that input argument is required."""
        with patch('sys.argv', ['prog']):
            with self.assertRaises(SystemExit):
                parse_args()


if __name__ == '__main__':
    unittest.main()
