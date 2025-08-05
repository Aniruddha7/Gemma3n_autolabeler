"""
Create Test Image for Demo

This script creates a simple test image to demonstrate
the image analysis capabilities of the Gemma 3n model.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_test_image():
    """Create a simple test image with shapes and text."""
    
    # Create a 400x300 image with white background
    img = Image.new('RGB', (400, 300), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw some shapes
    # Red circle (representing a person's head)
    draw.ellipse([50, 50, 100, 100], fill='red', outline='darkred', width=2)
    
    # Blue rectangle (representing a car)
    draw.rectangle([200, 150, 350, 200], fill='blue', outline='darkblue', width=2)
    
    # Green triangle (representing a tree)
    draw.polygon([(300, 50), (350, 100), (250, 100)], fill='green', outline='darkgreen', width=2)
    
    # Add some text
    try:
        # Try to use a default font
        font = ImageFont.load_default()
    except:
        font = None
    
    draw.text((10, 10), "Test Image for Gemma 3n", fill='black', font=font)
    draw.text((10, 250), "Contains: person, car, tree", fill='black', font=font)
    
    # Save the image
    os.makedirs('data/sample_images', exist_ok=True)
    img_path = 'data/sample_images/test_image.png'
    img.save(img_path)
    
    print(f"✅ Test image created: {img_path}")
    print("🖼️  Image contains: person (red circle), car (blue rectangle), tree (green triangle)")
    
    return img_path

if __name__ == "__main__":
    create_test_image() 