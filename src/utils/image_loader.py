"""Image loading utilities"""

from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


def load_image(image_path: str) -> Image.Image:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        PIL Image object
        
    Raises:
        FileNotFoundError: If image file doesn't exist
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(path)
    return image


def preprocess_image_for_pytorch(image: Image.Image, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """
    Preprocess image for PyTorch YOLO model.
    Uses letterboxing to maintain aspect ratio (same as Ultralytics).
    
    Args:
        image: PIL Image object
        target_size: Target size (width, height)
        
    Returns:
        Preprocessed numpy array ready for model input
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Letterbox resize (maintain aspect ratio with padding)
    target_w, target_h = target_size
    img_w, img_h = image.size
    
    # Calculate scaling factor
    scale = min(target_w / img_w, target_h / img_h)
    new_w = int(img_w * scale)
    new_h = int(img_h * scale)
    
    # Resize maintaining aspect ratio
    image_resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # Create new image with target size and paste resized image (centered)
    img_array = np.zeros((target_h, target_w, 3), dtype=np.float32)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    img_array[paste_y:paste_y+new_h, paste_x:paste_x+new_w] = np.array(image_resized, dtype=np.float32)
    
    # Normalize to [0, 1]
    img_array = img_array / 255.0
    
    # Convert HWC to CHW format
    img_array = np.transpose(img_array, (2, 0, 1))
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def preprocess_image_for_onnx(image: Image.Image, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """
    Preprocess image for ONNX YOLO model.
    
    Args:
        image: PIL Image object
        target_size: Target size (width, height)
        
    Returns:
        Preprocessed numpy array ready for ONNX model input
    """
    # Same preprocessing as PyTorch
    return preprocess_image_for_pytorch(image, target_size)

