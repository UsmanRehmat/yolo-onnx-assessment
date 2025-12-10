"""PyTorch inference using YOLO model"""

import torch
from ultralytics import YOLO
from pathlib import Path
from typing import Tuple, Dict, List
import numpy as np
from PIL import Image

from .utils.image_loader import load_image
from .utils.visualization import draw_detections


def run_pytorch_inference(
    model_path: str,
    image_path: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    save_output: bool = True,
    output_dir: str = "outputs"
) -> Dict:
    """
    Run inference using PyTorch YOLO model.
    
    Args:
        model_path: Path to YOLO model file (.pt)
        image_path: Path to input image
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
        save_output: Whether to save output image
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary containing detection results
    """
    print(f"\n{'='*60}")
    print("Running PyTorch Inference")
    print(f"{'='*60}")
    
    # Load model
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    print(f"Model loaded successfully!")
    print(f"Model type: {type(model)}")
    
    # Load image
    print(f"\nLoading image from: {image_path}")
    image = load_image(image_path)
    print(f"Image size: {image.size}")
    
    # Run inference
    print(f"\nRunning inference...")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    
    results = model.predict(
        image,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False
    )
    
    # Extract detections
    result = results[0]
    boxes = result.boxes
    
    # Get detection data
    num_detections = len(boxes)
    print(f"\nDetections found: {num_detections}")
    
    if num_detections > 0:
        # Extract boxes, scores, and class IDs
        boxes_xyxy = boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2] format
        scores = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        
        # Get class names
        class_names = [model.names[cls_id] for cls_id in class_ids]
        
        # Print detections
        print("\nDetection Details:")
        print("-" * 60)
        for i, (box, score, cls_id, cls_name) in enumerate(zip(boxes_xyxy, scores, class_ids, class_names)):
            print(f"Detection {i+1}:")
            print(f"  Class: {cls_name} (ID: {cls_id})")
            print(f"  Confidence: {score:.4f}")
            print(f"  Box: [{box[0]:.2f}, {box[1]:.2f}, {box[2]:.2f}, {box[3]:.2f}]")
        
        # Visualize and save
        if save_output:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True, parents=True)
            save_path = output_path / "pytorch_detections.png"
            
            # Normalize boxes for visualization (if needed)
            img_width, img_height = image.size
            boxes_normalized = boxes_xyxy.copy()
            boxes_normalized[:, [0, 2]] /= img_width
            boxes_normalized[:, [1, 3]] /= img_height
            
            draw_detections(
                image,
                boxes_normalized,
                scores,
                class_ids,
                class_names=class_names,
                save_path=str(save_path)
            )
        
        return {
            'boxes': boxes_xyxy,
            'scores': scores,
            'class_ids': class_ids,
            'class_names': class_names,
            'num_detections': num_detections
        }
    else:
        print("\nNo detections found!")
        return {
            'boxes': np.array([]),
            'scores': np.array([]),
            'class_ids': np.array([]),
            'class_names': [],
            'num_detections': 0
        }

