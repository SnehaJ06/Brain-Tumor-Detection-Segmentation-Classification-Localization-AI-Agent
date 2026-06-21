from PIL import Image

def load_image(image_path):
    """
    Loads a 2D MRI image (jpg/png) and converts to RGB.
    """
    image = Image.open(image_path).convert("RGB")
    return image
