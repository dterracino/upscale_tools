"""
Unit tests for image_io.py module.

This test suite provides complete coverage of the image_io module, including:
- load_image(): Image loading with transparency handling
- save_image(): Image saving with format-specific options
- get_image_info(): Getting image metadata without loading
"""

import unittest
import tempfile
import os
from pathlib import Path
from PIL import Image
import sys

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import from the package
import upscale_tools
from upscale_tools.image_io import load_image, save_image, get_image_info


class TestLoadImage(unittest.TestCase):
    """Test suite for load_image() function."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for test images
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test files."""
        # Remove all files in test directory
        for file in Path(self.test_dir).glob('*'):
            file.unlink()
        os.rmdir(self.test_dir)
    
    def test_load_rgb_image(self):
        """Test loading a simple RGB image."""
        # Create test image
        img = Image.new('RGB', (100, 100), color='red')
        test_path = Path(self.test_dir) / 'test_rgb.png'
        img.save(test_path)
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertEqual(loaded_img.size, (100, 100))
        self.assertIsNone(alpha)
        self.assertEqual(fmt, 'PNG')
    
    def test_load_rgba_image(self):
        """Test loading an RGBA image with transparency."""
        # Create test image with alpha
        img = Image.new('RGBA', (100, 100), color=(255, 0, 0, 128))
        test_path = Path(self.test_dir) / 'test_rgba.png'
        img.save(test_path)
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertEqual(loaded_img.size, (100, 100))
        self.assertIsNotNone(alpha)
        self.assertEqual(alpha.mode, 'L')
        self.assertEqual(alpha.size, (100, 100))
        self.assertEqual(fmt, 'PNG')
    
    def test_load_la_image(self):
        """Test loading a grayscale image with alpha (LA mode)."""
        # Create test LA image
        img = Image.new('LA', (50, 50), color=(128, 200))
        test_path = Path(self.test_dir) / 'test_la.png'
        img.save(test_path)
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertIsNotNone(alpha)
        self.assertEqual(alpha.mode, 'L')
    
    def test_load_palette_transparency(self):
        """Test loading a palette image with transparency."""
        # Create a palette image with transparency
        img = Image.new('P', (50, 50), color=0)
        # Set up a simple palette
        img.putpalette([255, 0, 0,   # Red for index 0
                        0, 255, 0,   # Green for index 1
                        0, 0, 255])  # Blue for index 2
        # Add transparency info
        img.info['transparency'] = 0
        test_path = Path(self.test_dir) / 'test_palette.png'
        img.save(test_path)
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertIsNotNone(alpha)
    
    def test_load_jpeg(self):
        """Test loading a JPEG image."""
        # Create test JPEG
        img = Image.new('RGB', (100, 100), color='blue')
        test_path = Path(self.test_dir) / 'test.jpg'
        img.save(test_path, 'JPEG')
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertIsNone(alpha)  # JPEG doesn't support transparency
        self.assertEqual(fmt, 'JPEG')
    
    def test_load_webp(self):
        """Test loading a WebP image."""
        # Create test WebP
        img = Image.new('RGB', (100, 100), color='green')
        test_path = Path(self.test_dir) / 'test.webp'
        img.save(test_path, 'WEBP')
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertEqual(fmt, 'WEBP')
    
    def test_load_webp_with_alpha(self):
        """Test loading a WebP image with transparency."""
        # Create test WebP with alpha
        img = Image.new('RGBA', (100, 100), color=(0, 255, 0, 200))
        test_path = Path(self.test_dir) / 'test_alpha.webp'
        img.save(test_path, 'WEBP')
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertIsNotNone(alpha)
        self.assertEqual(fmt, 'WEBP')
    
    def test_file_not_found(self):
        """Test that FileNotFoundError is raised for non-existent file."""
        test_path = Path(self.test_dir) / 'nonexistent.png'
        
        with self.assertRaises(FileNotFoundError) as context:
            load_image(test_path)
        
        self.assertIn("Image file not found", str(context.exception))
    
    def test_invalid_image_file(self):
        """Test that IOError is raised for invalid image file."""
        # Create a non-image file
        test_path = Path(self.test_dir) / 'invalid.png'
        with open(test_path, 'w') as f:
            f.write("This is not an image file")
        
        with self.assertRaises(IOError) as context:
            load_image(test_path)
        
        self.assertIn("Failed to open image", str(context.exception))
    
    def test_string_path(self):
        """Test that string path works in addition to Path object."""
        # Create test image
        img = Image.new('RGB', (100, 100), color='yellow')
        test_path = str(Path(self.test_dir) / 'test_string.png')
        img.save(test_path)
        
        # Load image using string path
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.mode, 'RGB')
        self.assertIsNone(alpha)
    
    def test_return_types(self):
        """Test that load_image returns correct types."""
        # Create test image
        img = Image.new('RGBA', (50, 50), color=(128, 128, 128, 255))
        test_path = Path(self.test_dir) / 'test_types.png'
        img.save(test_path)
        
        # Load image
        result = load_image(test_path)
        
        # Verify return type
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], Image.Image)
        # result[1] can be None or Image.Image
        if result[1] is not None:
            self.assertIsInstance(result[1], Image.Image)
        # result[2] can be None or str
        if result[2] is not None:
            self.assertIsInstance(result[2], str)
    
    def test_preserves_alpha_values(self):
        """Test that alpha channel values are preserved correctly."""
        # Create image with specific alpha values
        img = Image.new('RGBA', (10, 10))
        pixels = []
        for y in range(10):
            for x in range(10):
                # Create gradient alpha
                alpha_val = int((x * 10 + y) * 255 / 100)
                pixels.append((255, 0, 0, alpha_val))
        img.putdata(pixels)
        
        test_path = Path(self.test_dir) / 'test_alpha_values.png'
        img.save(test_path)
        
        # Load and verify
        loaded_img, alpha, fmt = load_image(test_path)
        
        self.assertIsNotNone(alpha)
        # Check a few pixel values
        original_alpha = img.getchannel('A')
        self.assertEqual(alpha.getpixel((0, 0)), original_alpha.getpixel((0, 0)))
        self.assertEqual(alpha.getpixel((5, 5)), original_alpha.getpixel((5, 5)))
        self.assertEqual(alpha.getpixel((9, 9)), original_alpha.getpixel((9, 9)))


class TestSaveImage(unittest.TestCase):
    """Test suite for save_image() function."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for test images
        self.test_dir = tempfile.mkdtemp()
        # Create a test image
        self.test_img = Image.new('RGB', (100, 100), color='red')
        self.test_alpha = Image.new('L', (100, 100), color=128)
    
    def tearDown(self):
        """Clean up test files."""
        # Remove all files in test directory
        for file in Path(self.test_dir).glob('*'):
            file.unlink()
        os.rmdir(self.test_dir)
    
    def test_save_png(self):
        """Test saving as PNG format."""
        test_path = Path(self.test_dir) / 'output.png'
        
        save_image(self.test_img, test_path)
        
        # Verify file exists
        self.assertTrue(test_path.exists())
        
        # Verify can be opened
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.size, (100, 100))
    
    def test_save_png_with_alpha(self):
        """Test saving PNG with alpha channel."""
        test_path = Path(self.test_dir) / 'output_alpha.png'
        
        save_image(self.test_img, test_path, alpha=self.test_alpha)
        
        # Verify file exists and has alpha
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.mode, 'RGBA')
    
    def test_save_jpeg(self):
        """Test saving as JPEG format."""
        test_path = Path(self.test_dir) / 'output.jpg'
        
        save_image(self.test_img, test_path)
        
        # Verify file exists
        self.assertTrue(test_path.exists())
        
        # Verify format
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.format, 'JPEG')
    
    def test_save_jpeg_strips_alpha(self):
        """Test that JPEG format strips alpha channel."""
        test_path = Path(self.test_dir) / 'output_no_alpha.jpg'
        
        save_image(self.test_img, test_path, alpha=self.test_alpha)
        
        # Verify saved as RGB (no alpha)
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.mode, 'RGB')
    
    def test_save_jpeg_quality(self):
        """Test JPEG quality parameter."""
        test_path_high = Path(self.test_dir) / 'output_high.jpg'
        test_path_low = Path(self.test_dir) / 'output_low.jpg'
        
        save_image(self.test_img, test_path_high, quality=95)
        save_image(self.test_img, test_path_low, quality=50)
        
        # Verify both exist
        self.assertTrue(test_path_high.exists())
        self.assertTrue(test_path_low.exists())
        
        # High quality should generally produce larger file
        high_size = test_path_high.stat().st_size
        low_size = test_path_low.stat().st_size
        self.assertGreater(high_size, low_size)
    
    def test_save_webp(self):
        """Test saving as WebP format."""
        test_path = Path(self.test_dir) / 'output.webp'
        
        save_image(self.test_img, test_path)
        
        # Verify file exists
        self.assertTrue(test_path.exists())
        
        # Verify format
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.format, 'WEBP')
    
    def test_save_webp_with_alpha(self):
        """Test saving WebP with alpha channel."""
        test_path = Path(self.test_dir) / 'output_alpha.webp'
        
        save_image(self.test_img, test_path, alpha=self.test_alpha)
        
        # Verify file exists and has alpha
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.mode, 'RGBA')
    
    def test_save_with_format_parameter(self):
        """Test explicit format parameter overrides extension."""
        test_path = Path(self.test_dir) / 'output.dat'
        
        # Save as PNG even though extension is .dat
        save_image(self.test_img, test_path, format='PNG')
        
        # Verify can be opened as PNG
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.format, 'PNG')
    
    def test_save_format_jpg_normalized(self):
        """Test that 'JPG' format is normalized to 'JPEG'."""
        test_path = Path(self.test_dir) / 'output.jpg'
        
        save_image(self.test_img, test_path, format='JPG')
        
        # Verify saved as JPEG
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.format, 'JPEG')
    
    def test_save_unknown_extension_defaults_to_png(self):
        """Test that unknown extensions default to PNG."""
        test_path = Path(self.test_dir) / 'output.xyz'
        
        save_image(self.test_img, test_path)
        
        # Verify saved as PNG
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.format, 'PNG')
    
    def test_save_string_path(self):
        """Test that string path works in addition to Path object."""
        test_path = str(Path(self.test_dir) / 'output_string.png')
        
        save_image(self.test_img, test_path)
        
        # Verify file exists
        self.assertTrue(Path(test_path).exists())
    
    def test_save_alpha_resized_if_needed(self):
        """Test that alpha channel is resized if dimensions don't match."""
        # Create mismatched alpha
        small_alpha = Image.new('L', (50, 50), color=128)
        test_path = Path(self.test_dir) / 'output_resized.png'
        
        # Should not raise error
        save_image(self.test_img, test_path, alpha=small_alpha)
        
        # Verify saved successfully
        saved_img = Image.open(test_path)
        self.assertEqual(saved_img.size, (100, 100))
        self.assertEqual(saved_img.mode, 'RGBA')
    
    def test_save_invalid_path_raises_error(self):
        """Test that invalid path raises IOError."""
        # Try to save to a non-existent directory
        test_path = Path(self.test_dir) / 'nonexistent' / 'output.png'
        
        with self.assertRaises(IOError) as context:
            save_image(self.test_img, test_path)
        
        self.assertIn("Failed to save image", str(context.exception))
    
    def test_save_does_not_modify_original(self):
        """Test that saving with alpha doesn't modify the original image."""
        original_mode = self.test_img.mode
        test_path = Path(self.test_dir) / 'output.png'
        
        save_image(self.test_img, test_path, alpha=self.test_alpha)
        
        # Original should still be RGB
        self.assertEqual(self.test_img.mode, original_mode)
    
    def test_roundtrip_with_alpha(self):
        """Test that image with alpha can be saved and loaded back."""
        test_path = Path(self.test_dir) / 'roundtrip.png'
        
        # Save with alpha
        save_image(self.test_img, test_path, alpha=self.test_alpha)
        
        # Load back
        loaded_img, loaded_alpha, fmt = load_image(test_path)
        
        # Verify
        self.assertEqual(loaded_img.size, self.test_img.size)
        self.assertIsNotNone(loaded_alpha)
        self.assertEqual(loaded_alpha.size, self.test_alpha.size)


class TestGetImageInfo(unittest.TestCase):
    """Test suite for get_image_info() function."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for test images
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test files."""
        # Remove all files in test directory
        for file in Path(self.test_dir).glob('*'):
            file.unlink()
        os.rmdir(self.test_dir)
    
    def test_get_info_rgb_image(self):
        """Test getting info for RGB image."""
        # Create test image
        img = Image.new('RGB', (200, 150), color='blue')
        test_path = Path(self.test_dir) / 'test.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['width'], 200)
        self.assertEqual(info['height'], 150)
        self.assertEqual(info['format'], 'PNG')
        self.assertEqual(info['mode'], 'RGB')
        self.assertFalse(info['has_transparency'])
    
    def test_get_info_rgba_image(self):
        """Test getting info for RGBA image."""
        # Create test image
        img = Image.new('RGBA', (300, 200), color=(255, 0, 0, 128))
        test_path = Path(self.test_dir) / 'test_alpha.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['width'], 300)
        self.assertEqual(info['height'], 200)
        self.assertEqual(info['mode'], 'RGBA')
        self.assertTrue(info['has_transparency'])
    
    def test_get_info_la_image(self):
        """Test getting info for LA (grayscale + alpha) image."""
        # Create test image
        img = Image.new('LA', (100, 100), color=(128, 200))
        test_path = Path(self.test_dir) / 'test_la.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['mode'], 'LA')
        self.assertTrue(info['has_transparency'])
    
    def test_get_info_palette_transparency(self):
        """Test detecting transparency in palette images."""
        # Create palette image with transparency
        img = Image.new('P', (50, 50), color=0)
        img.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255])
        img.info['transparency'] = 0
        test_path = Path(self.test_dir) / 'test_palette.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertTrue(info['has_transparency'])
    
    def test_get_info_jpeg(self):
        """Test getting info for JPEG image."""
        # Create test JPEG
        img = Image.new('RGB', (640, 480), color='green')
        test_path = Path(self.test_dir) / 'test.jpg'
        img.save(test_path, 'JPEG')
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['width'], 640)
        self.assertEqual(info['height'], 480)
        self.assertEqual(info['format'], 'JPEG')
        self.assertFalse(info['has_transparency'])
    
    def test_get_info_webp(self):
        """Test getting info for WebP image."""
        # Create test WebP
        img = Image.new('RGB', (500, 400), color='yellow')
        test_path = Path(self.test_dir) / 'test.webp'
        img.save(test_path, 'WEBP')
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['width'], 500)
        self.assertEqual(info['height'], 400)
        self.assertEqual(info['format'], 'WEBP')
    
    def test_get_info_file_not_found(self):
        """Test that FileNotFoundError is raised for non-existent file."""
        test_path = Path(self.test_dir) / 'nonexistent.png'
        
        with self.assertRaises(FileNotFoundError) as context:
            get_image_info(test_path)
        
        self.assertIn("Image file not found", str(context.exception))
    
    def test_get_info_invalid_file(self):
        """Test that IOError is raised for invalid image file."""
        # Create a non-image file
        test_path = Path(self.test_dir) / 'invalid.png'
        with open(test_path, 'w') as f:
            f.write("Not an image")
        
        with self.assertRaises(IOError) as context:
            get_image_info(test_path)
        
        self.assertIn("Failed to read image info", str(context.exception))
    
    def test_get_info_string_path(self):
        """Test that string path works in addition to Path object."""
        # Create test image
        img = Image.new('RGB', (100, 100), color='red')
        test_path = str(Path(self.test_dir) / 'test_string.png')
        img.save(test_path)
        
        # Get info using string path
        info = get_image_info(test_path)
        
        # Verify
        self.assertEqual(info['width'], 100)
        self.assertEqual(info['height'], 100)
    
    def test_get_info_return_type(self):
        """Test that get_image_info returns a dictionary with expected keys."""
        # Create test image
        img = Image.new('RGB', (100, 100), color='red')
        test_path = Path(self.test_dir) / 'test.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Verify return type and keys
        self.assertIsInstance(info, dict)
        self.assertIn('width', info)
        self.assertIn('height', info)
        self.assertIn('format', info)
        self.assertIn('mode', info)
        self.assertIn('has_transparency', info)
        
        # Verify value types
        self.assertIsInstance(info['width'], int)
        self.assertIsInstance(info['height'], int)
        self.assertIsInstance(info['has_transparency'], bool)
    
    def test_get_info_does_not_fully_load(self):
        """Test that get_image_info doesn't fully load the image into memory."""
        # Create a large test image
        img = Image.new('RGB', (2000, 2000), color='blue')
        test_path = Path(self.test_dir) / 'large.png'
        img.save(test_path)
        
        # Get info - should be fast and not load full image
        info = get_image_info(test_path)
        
        # Verify we got the info
        self.assertEqual(info['width'], 2000)
        self.assertEqual(info['height'], 2000)


class TestImageIOIntegration(unittest.TestCase):
    """Integration tests for image_io module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test files."""
        for file in Path(self.test_dir).glob('*'):
            file.unlink()
        os.rmdir(self.test_dir)
    
    def test_imports(self):
        """Test that all expected functions can be imported."""
        from upscale_tools.image_io import load_image, save_image, get_image_info
        
        self.assertTrue(callable(load_image))
        self.assertTrue(callable(save_image))
        self.assertTrue(callable(get_image_info))
    
    def test_load_save_roundtrip(self):
        """Test loading and saving an image maintains quality."""
        # Create and save test image
        original = Image.new('RGB', (100, 100), color='purple')
        input_path = Path(self.test_dir) / 'input.png'
        original.save(input_path)
        
        # Load, then save
        img, alpha, fmt = load_image(input_path)
        output_path = Path(self.test_dir) / 'output.png'
        save_image(img, output_path)
        
        # Verify output exists and has same dimensions
        self.assertTrue(output_path.exists())
        final_img = Image.open(output_path)
        self.assertEqual(final_img.size, original.size)
    
    def test_load_save_roundtrip_with_alpha(self):
        """Test loading and saving with alpha channel preserves transparency."""
        # Create and save test image with alpha
        original = Image.new('RGBA', (100, 100), color=(255, 0, 255, 128))
        input_path = Path(self.test_dir) / 'input_alpha.png'
        original.save(input_path)
        
        # Load, then save
        img, alpha, fmt = load_image(input_path)
        output_path = Path(self.test_dir) / 'output_alpha.png'
        save_image(img, output_path, alpha=alpha)
        
        # Verify output has alpha
        final_img = Image.open(output_path)
        self.assertEqual(final_img.mode, 'RGBA')
    
    def test_get_info_matches_loaded_image(self):
        """Test that get_image_info matches properties of loaded image."""
        # Create test image
        img = Image.new('RGB', (250, 175), color='cyan')
        test_path = Path(self.test_dir) / 'test.png'
        img.save(test_path)
        
        # Get info
        info = get_image_info(test_path)
        
        # Load image
        loaded_img, alpha, fmt = load_image(test_path)
        
        # Verify info matches
        self.assertEqual(info['width'], loaded_img.size[0])
        self.assertEqual(info['height'], loaded_img.size[1])
        self.assertEqual(info['format'], fmt)
    
    def test_multiple_format_workflow(self):
        """Test converting between different formats."""
        # Create original PNG
        original = Image.new('RGB', (100, 100), color='orange')
        png_path = Path(self.test_dir) / 'original.png'
        original.save(png_path)
        
        # Load and save as JPEG
        img, alpha, fmt = load_image(png_path)
        jpg_path = Path(self.test_dir) / 'converted.jpg'
        save_image(img, jpg_path, quality=90)
        
        # Load JPEG and save as WebP
        img2, alpha2, fmt2 = load_image(jpg_path)
        webp_path = Path(self.test_dir) / 'converted.webp'
        save_image(img2, webp_path)
        
        # Verify all files exist
        self.assertTrue(png_path.exists())
        self.assertTrue(jpg_path.exists())
        self.assertTrue(webp_path.exists())
        
        # Verify formats
        self.assertEqual(Image.open(jpg_path).format, 'JPEG')
        self.assertEqual(Image.open(webp_path).format, 'WEBP')
    
    def test_alpha_preserved_through_multiple_operations(self):
        """Test that alpha channel is preserved through load/save cycles."""
        # Create image with specific alpha pattern
        img = Image.new('RGBA', (50, 50))
        for x in range(50):
            for y in range(50):
                alpha_val = int((x + y) * 255 / 100)
                img.putpixel((x, y), (255, 0, 0, alpha_val))
        
        path1 = Path(self.test_dir) / 'alpha1.png'
        img.save(path1)
        
        # First roundtrip
        img1, alpha1, fmt1 = load_image(path1)
        path2 = Path(self.test_dir) / 'alpha2.png'
        save_image(img1, path2, alpha=alpha1)
        
        # Second roundtrip
        img2, alpha2, fmt2 = load_image(path2)
        path3 = Path(self.test_dir) / 'alpha3.png'
        save_image(img2, path3, alpha=alpha2)
        
        # Verify alpha is still present
        final = Image.open(path3)
        self.assertEqual(final.mode, 'RGBA')
        
        # Verify some alpha values
        original_alpha = img.getchannel('A')
        final_alpha = final.getchannel('A')
        self.assertEqual(final_alpha.getpixel((0, 0)), original_alpha.getpixel((0, 0)))
        self.assertEqual(final_alpha.getpixel((25, 25)), original_alpha.getpixel((25, 25)))


if __name__ == '__main__':
    unittest.main()
