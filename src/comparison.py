"""Compare PyTorch and ONNX inference results"""

import numpy as np
from typing import Dict, Tuple
from PIL import Image

from .utils.image_loader import load_image
from .utils.visualization import visualize_comparison


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.
    
    Args:
        box1: Bounding box [x1, y1, x2, y2]
        box2: Bounding box [x1, y1, x2, y2]
        
    Returns:
        IoU value between 0 and 1
    """
    # Calculate intersection area
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 < x1 or y2 < y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    
    # Calculate union area
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def match_detections(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Match detections between two sets of boxes using IoU.
    
    Args:
        boxes1: First set of boxes [N1, 4]
        boxes2: Second set of boxes [N2, 4]
        iou_threshold: Minimum IoU to consider a match
        
    Returns:
        Tuple of (matched_indices_1, matched_indices_2, iou_scores)
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.array([]), np.array([]), np.array([])
    
    matched_1 = []
    matched_2 = []
    iou_scores = []
    
    used_2 = set()
    
    for i, box1 in enumerate(boxes1):
        best_iou = 0.0
        best_j = -1
        
        for j, box2 in enumerate(boxes2):
            if j in used_2:
                continue
            
            iou = calculate_iou(box1, box2)
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_j = j
        
        if best_j >= 0:
            matched_1.append(i)
            matched_2.append(best_j)
            iou_scores.append(best_iou)
            used_2.add(best_j)
    
    return np.array(matched_1), np.array(matched_2), np.array(iou_scores)


def compare_results(
    pytorch_results: Dict,
    onnx_results: Dict,
    image_path: str,
    iou_threshold: float = 0.5,
    save_comparison: bool = True,
    output_dir: str = "outputs"
) -> Dict:
    """
    Compare PyTorch and ONNX inference results.
    
    Args:
        pytorch_results: Results from PyTorch inference
        onnx_results: Results from ONNX inference
        image_path: Path to input image
        iou_threshold: IoU threshold for matching detections
        save_comparison: Whether to save comparison visualization
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary with comparison metrics
    """
    print(f"\n{'='*60}")
    print("Comparing PyTorch vs ONNX Results")
    print(f"{'='*60}")
    
    pytorch_boxes = pytorch_results['boxes']
    pytorch_scores = pytorch_results['scores']
    pytorch_class_ids = pytorch_results['class_ids']
    pytorch_class_names = pytorch_results.get('class_names', [])
    
    onnx_boxes = onnx_results['boxes']
    onnx_scores = onnx_results['scores']
    onnx_class_ids = onnx_results['class_ids']
    onnx_class_names = onnx_results.get('class_names', [])
    
    print(f"\nPyTorch detections: {len(pytorch_boxes)}")
    print(f"ONNX detections: {len(onnx_boxes)}")
    
    # Match detections
    matched_pytorch, matched_onnx, iou_values = match_detections(
        pytorch_boxes,
        onnx_boxes,
        iou_threshold
    )
    
    print(f"\nMatched detections: {len(matched_pytorch)}")
    
    if len(iou_values) > 0:
        print(f"\nIoU Statistics:")
        print(f"  Mean IoU: {np.mean(iou_values):.4f}")
        print(f"  Median IoU: {np.median(iou_values):.4f}")
        print(f"  Min IoU: {np.min(iou_values):.4f}")
        print(f"  Max IoU: {np.max(iou_values):.4f}")
        print(f"  Std IoU: {np.std(iou_values):.4f}")
        
        print(f"\nMatched Detection Details:")
        print("-" * 60)
        for i, (pt_idx, onnx_idx, iou) in enumerate(zip(matched_pytorch, matched_onnx, iou_values)):
            pt_class = pytorch_class_names[pt_idx] if pt_idx < len(pytorch_class_names) else f"Class {pytorch_class_ids[pt_idx]}"
            onnx_class = onnx_class_names[onnx_idx] if onnx_idx < len(onnx_class_names) else f"Class {onnx_class_ids[onnx_idx]}"
            
            print(f"Match {i+1}:")
            print(f"  PyTorch: {pt_class} (conf: {pytorch_scores[pt_idx]:.4f})")
            print(f"  ONNX:    {onnx_class} (conf: {onnx_scores[onnx_idx]:.4f})")
            print(f"  IoU:     {iou:.4f}")
            
            if pytorch_class_ids[pt_idx] != onnx_class_ids[onnx_idx]:
                print(f"  ⚠ Warning: Class mismatch!")
    else:
        print("\nNo matched detections found!")
    
    # Count unmatched detections
    unmatched_pytorch = len(pytorch_boxes) - len(matched_pytorch)
    unmatched_onnx = len(onnx_boxes) - len(matched_onnx)
    
    print(f"\nUnmatched detections:")
    print(f"  PyTorch only: {unmatched_pytorch}")
    print(f"  ONNX only: {unmatched_onnx}")
    
    # Create comparison visualization
    if save_comparison:
        image = load_image(image_path)
        from pathlib import Path
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        save_path = output_path / "comparison.png"
        
        # Use all class names from PyTorch (should be same)
        all_class_names = pytorch_class_names if len(pytorch_class_names) > 0 else onnx_class_names
        
        visualize_comparison(
            image,
            pytorch_boxes,
            pytorch_scores,
            pytorch_class_ids,
            onnx_boxes,
            onnx_scores,
            onnx_class_ids,
            class_names=all_class_names,
            save_path=str(save_path)
        )
    
    return {
        'num_pytorch_detections': len(pytorch_boxes),
        'num_onnx_detections': len(onnx_boxes),
        'num_matched': len(matched_pytorch),
        'mean_iou': np.mean(iou_values) if len(iou_values) > 0 else 0.0,
        'median_iou': np.median(iou_values) if len(iou_values) > 0 else 0.0,
        'min_iou': np.min(iou_values) if len(iou_values) > 0 else 0.0,
        'max_iou': np.max(iou_values) if len(iou_values) > 0 else 0.0,
        'iou_values': iou_values.tolist() if len(iou_values) > 0 else [],
        'matched_pytorch_indices': matched_pytorch.tolist(),
        'matched_onnx_indices': matched_onnx.tolist(),
        'unmatched_pytorch': unmatched_pytorch,
        'unmatched_onnx': unmatched_onnx
    }

