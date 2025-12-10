"""Visualization utilities for detection results"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path


def draw_detections(
    image: Image.Image,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> Image.Image:
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image: PIL Image object
        boxes: Bounding boxes in format [x1, y1, x2, y2] (normalized or pixel coordinates)
        scores: Confidence scores
        class_ids: Class IDs
        class_names: Optional list of class names
        save_path: Optional path to save the image
        
    Returns:
        PIL Image with drawn detections
    """
    # Create a copy of the image
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    # Color palette for different classes
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
        (128, 0, 128),  # Purple
        (255, 165, 0),  # Orange
    ]
    
    img_width, img_height = img_copy.size
    
    for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
        # Get box coordinates
        x1, y1, x2, y2 = box
        
        # Convert normalized coordinates to pixel coordinates if needed
        if x1 < 1.0 and y1 < 1.0 and x2 < 1.0 and y2 < 1.0:
            x1 = x1 * img_width
            y1 = y1 * img_height
            x2 = x2 * img_width
            y2 = y2 * img_height
        
        # Get color for this class
        color = colors[class_id % len(colors)]
        
        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        # Prepare label text
        class_name = class_names[class_id] if class_names and class_id < len(class_names) else f"Class {class_id}"
        label = f"{class_name}: {score:.2f}"
        
        # Get text size
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Draw label background
        draw.rectangle(
            [x1, y1 - text_height - 4, x1 + text_width + 4, y1],
            fill=color
        )
        
        # Draw label text
        draw.text((x1 + 2, y1 - text_height - 2), label, fill=(255, 255, 255), font=font)
    
    # Save if path provided
    if save_path:
        img_copy.save(save_path)
        print(f"Detection visualization saved to: {save_path}")
    
    return img_copy


def visualize_comparison(
    image: Image.Image,
    pytorch_boxes: np.ndarray,
    pytorch_scores: np.ndarray,
    pytorch_class_ids: np.ndarray,
    onnx_boxes: np.ndarray,
    onnx_scores: np.ndarray,
    onnx_class_ids: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
):
    """
    Create a side-by-side comparison visualization.
    
    Args:
        image: Original PIL Image
        pytorch_boxes: PyTorch detection boxes
        pytorch_scores: PyTorch detection scores
        pytorch_class_ids: PyTorch class IDs
        onnx_boxes: ONNX detection boxes
        onnx_scores: ONNX detection scores
        onnx_class_ids: ONNX class IDs
        class_names: Optional list of class names
        save_path: Optional path to save the comparison image
    """
    # Create two separate visualizations
    img_pytorch = draw_detections(image, pytorch_boxes, pytorch_scores, pytorch_class_ids, class_names)
    img_onnx = draw_detections(image, onnx_boxes, onnx_scores, onnx_class_ids, class_names)
    
    # Create side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    axes[0].imshow(img_pytorch)
    axes[0].set_title("PyTorch Detections", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(img_onnx)
    axes[1].set_title("ONNX Detections", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison visualization saved to: {save_path}")
    
    plt.show()

