from upscale_tools import load_image, save_image, get_image_info
from PIL import Image
import numpy as np

# Create a small test image
print("Creating test image...")
test_img = Image.new('RGB', (100, 100), color='red')
test_img.save('test_input.png')

# Test image info
print("\nTesting get_image_info()...")
info = get_image_info('test_input.png')
print(f"  Width: {info['width']}")
print(f"  Height: {info['height']}")
print(f"  Format: {info['format']}")
print(f"  Has transparency: {info['has_transparency']}")

# Test load
print("\nTesting load_image()...")
img, alpha, fmt = load_image('test_input.png')
print(f"  Loaded: {img.size}")
print(f"  Alpha: {alpha}")
print(f"  Format: {fmt}")

# Test save
print("\nTesting save_image()...")
save_image(img, 'test_output.png')
print("  ✓ Saved successfully")

print("\n✅ All library tests passed!")