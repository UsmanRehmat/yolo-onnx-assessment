"""ONNX inference using converted YOLO model"""

import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from PIL import Image

from .utils.image_loader import load_image, preprocess_image_for_onnx
from .utils.visualization import draw_detections


def run_onnx_inference(
    model_path: str,
    image_path: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    save_output: bool = True,
    output_dir: str = "outputs"
) -> Dict:
    """
    Run inference using ONNX YOLO model.
    
    Args:
        model_path: Path to ONNX model file (.onnx)
        image_path: Path to input image
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
        save_output: Whether to save output image
        output_dir: Directory to save outputs
        
    Returns:
        Dictionary containing detection results
    """
    print(f"\n{'='*60}")
    print("Running ONNX Inference")
    print(f"{'='*60}")
    
    # Load ONNX model
    print(f"Loading ONNX model from: {model_path}")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    
    # Create ONNX Runtime session
    providers = ['CPUExecutionProvider']
    if ort.get_device() == 'GPU':
        providers.insert(0, 'CUDAExecutionProvider')
    
    session = ort.InferenceSession(model_path, providers=providers)
    print(f"Model loaded successfully!")
    print(f"Providers: {session.get_providers()}")
    
    # Get model input/output info
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_names = [output.name for output in session.get_outputs()]
    
    print(f"\nModel Info:")
    print(f"  Input name: {input_name}")
    print(f"  Input shape: {input_shape}")
    print(f"  Output names: {output_names}")
    
    # Load and preprocess image
    print(f"\nLoading image from: {image_path}")
    image = load_image(image_path)
    print(f"Image size: {image.size}")
    
    # Preprocess image
    img_array = preprocess_image_for_onnx(image)
    print(f"Preprocessed image shape: {img_array.shape}")
    
    # Run inference
    print(f"\nRunning inference...")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    
    outputs = session.run(output_names, {input_name: img_array})
    
    # Debug: Print output shapes
    print(f"\nModel output shapes:")
    for i, output in enumerate(outputs):
        print(f"  Output {i}: shape={output.shape}, dtype={output.dtype}")
    
    predictions = outputs[0]  # Shape: [1, features, num_detections] or [1, num_detections, features]
    
    # Handle different output formats
    # Ultralytics YOLO11 exports as [batch, 84, 8400] = [batch, features, num_detections]
    # Format: [x_center, y_center, width, height, class_prob_0, ..., class_prob_79]
    # Total: 4 box coords + 80 class probs = 84 features
    
    if len(predictions.shape) == 3:
        _, dim1, dim2 = predictions.shape
        
        # Check if format is [batch, features, num_detections] or [batch, num_detections, features]
        if dim1 == 84 or dim1 == 85:
            # Format: [batch, features, num_detections] - need to transpose
            print(f"Detected format [batch, features, num_detections] = [1, {dim1}, {dim2}]")
            predictions = predictions.transpose(0, 2, 1)  # Transpose to [batch, num_detections, features]
            predictions = predictions[0]  # Remove batch dimension: [num_detections, features]
        elif dim2 == 84 or dim2 == 85:
            # Format: [batch, num_detections, features] - already correct
            print(f"Detected format [batch, num_detections, features] = [1, {dim1}, {dim2}]")
            predictions = predictions[0]  # Remove batch dimension: [num_detections, features]
        elif dim1 == 6:
            # Post-NMS format: [batch, num_detections, 6] = [x1, y1, x2, y2, conf, class_id]
            print("Detected post-NMS output format [x1, y1, x2, y2, conf, class_id]")
            detections = predictions[0]  # Remove batch dimension
            
            # Filter by confidence
            valid_mask = detections[:, 4] > conf_threshold
            detections = detections[valid_mask]
            
            if len(detections) > 0:
                boxes = detections[:, :4]  # [x1, y1, x2, y2]
                scores = detections[:, 4]   # confidence
                class_ids = detections[:, 5].astype(int)  # class_id
                
                # Convert boxes from normalized to pixel coordinates if needed
                img_width, img_height = image.size
                if boxes.max() <= 1.0:
                    boxes[:, [0, 2]] *= img_width
                    boxes[:, [1, 3]] *= img_height
                
                # Skip NMS for post-NMS format
                num_detections = len(boxes)
                print(f"\nDetections found: {num_detections}")
                
                if num_detections > 0:
                    class_names = get_coco_class_names()
                    detected_class_names = []
                    for cls_id in class_ids:
                        if 0 <= cls_id < len(class_names):
                            detected_class_names.append(class_names[cls_id])
                        else:
                            detected_class_names.append(f"Class_{cls_id}")
                    
                    # Return early for post-NMS format
                    if save_output:
                        output_path = Path(output_dir)
                        output_path.mkdir(exist_ok=True, parents=True)
                        save_path = output_path / "onnx_detections.png"
                        
                        img_width, img_height = image.size
                        boxes_normalized = boxes.copy()
                        boxes_normalized[:, [0, 2]] /= img_width
                        boxes_normalized[:, [1, 3]] /= img_height
                        
                        draw_detections(
                            image,
                            boxes_normalized,
                            scores,
                            class_ids,
                            class_names=detected_class_names,
                            save_path=str(save_path)
                        )
                    
                    return {
                        'boxes': boxes,
                        'scores': scores,
                        'class_ids': class_ids,
                        'class_names': detected_class_names,
                        'num_detections': num_detections
                    }
                else:
                    return {
                        'boxes': np.array([]),
                        'scores': np.array([]),
                        'class_ids': np.array([]),
                        'class_names': [],
                        'num_detections': 0
                    }
            else:
                return {
                    'boxes': np.array([]),
                    'scores': np.array([]),
                    'class_ids': np.array([]),
                    'class_names': [],
                    'num_detections': 0
                }
        else:
            # Unknown format, try to process
            print(f"Unknown format, attempting to process shape {predictions.shape}")
            predictions = predictions[0] if len(predictions.shape) > 1 else predictions
    else:
        # 2D array, use as is
        predictions = predictions[0] if len(predictions.shape) > 1 else predictions
    
    # Process pre-NMS format: [num_detections, features]
    # Features: [x_center, y_center, width, height, class_prob_0, ..., class_prob_79]
    print(f"Processing predictions shape: {predictions.shape}")
    boxes, scores, class_ids = postprocess_yolo_output(
        predictions,
        image.size,
        conf_threshold,
        iou_threshold
    )
    
    num_detections = len(boxes)
    print(f"\nDetections found: {num_detections}")
    
    if num_detections > 0:
        # Get class names (COCO dataset classes)
        class_names = get_coco_class_names()
        
        # Add bounds checking for class IDs
        detected_class_names = []
        for cls_id in class_ids:
            if 0 <= cls_id < len(class_names):
                detected_class_names.append(class_names[cls_id])
            else:
                print(f"Warning: Class ID {cls_id} is out of bounds (max: {len(class_names)-1})")
                detected_class_names.append(f"Class_{cls_id}")
        
        # Print detections
        print("\nDetection Details:")
        print("-" * 60)
        for i, (box, score, cls_id, cls_name) in enumerate(zip(boxes, scores, class_ids, detected_class_names)):
            print(f"Detection {i+1}:")
            print(f"  Class: {cls_name} (ID: {cls_id})")
            print(f"  Confidence: {score:.4f}")
            print(f"  Box: [{box[0]:.2f}, {box[1]:.2f}, {box[2]:.2f}, {box[3]:.2f}]")
        
        # Visualize and save
        if save_output:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True, parents=True)
            save_path = output_path / "onnx_detections.png"
            
            # Normalize boxes for visualization
            img_width, img_height = image.size
            boxes_normalized = boxes.copy()
            boxes_normalized[:, [0, 2]] /= img_width
            boxes_normalized[:, [1, 3]] /= img_height
            
            draw_detections(
                image,
                boxes_normalized,
                scores,
                class_ids,
                class_names=detected_class_names,
                save_path=str(save_path)
            )
        
        return {
            'boxes': boxes,
            'scores': scores,
            'class_ids': class_ids,
            'class_names': detected_class_names,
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


def postprocess_yolo_output(
    predictions: np.ndarray,
    image_size: Tuple[int, int],
    conf_threshold: float,
    iou_threshold: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Post-process YOLO model output to get boxes, scores, and class IDs.
    
    Args:
        predictions: Raw model output [num_detections, 84] or [num_detections, 85]
        image_size: Original image size (width, height)
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Tuple of (boxes, scores, class_ids)
    """
    img_width, img_height = image_size
    
    # Extract boxes and scores
    boxes = []
    scores = []
    class_ids = []
    
    # YOLO11 ONNX format: [x_center, y_center, width, height, class_prob_0, ..., class_prob_79]
    # Total: 4 box coords + 80 class probs = 84 features
    # OR older format: [x_center, y_center, width, height, obj_conf, class_probs...] = 85 features
    
    num_features = predictions.shape[1] if len(predictions.shape) > 1 else len(predictions)
    
    if num_features == 84:
        # YOLO11 format: no separate objectness confidence
        # Coordinates are in model input space (640x640) with letterboxing
        # Need to scale back to original image size accounting for letterbox padding
        model_input_size = 640
        
        # Calculate letterbox scaling (same as preprocessing)
        scale = min(model_input_size / img_width, model_input_size / img_height)
        new_w = int(img_width * scale)
        new_h = int(img_height * scale)
        pad_x = (model_input_size - new_w) / 2
        pad_y = (model_input_size - new_h) / 2
        
        for pred in predictions:
            x_center, y_center, width, height = pred[:4]
            class_probs = pred[4:]  # 80 class probabilities
            
            # Get class with highest probability
            class_id = np.argmax(class_probs)
            confidence = class_probs[class_id]  # Use max class probability as confidence
            
            if confidence > conf_threshold:
                # Remove letterbox padding
                x_center_unpad = x_center - pad_x
                y_center_unpad = y_center - pad_y
                
                # Scale from model input space to original image space
                x1 = (x_center_unpad - width / 2) / scale
                y1 = (y_center_unpad - height / 2) / scale
                x2 = (x_center_unpad + width / 2) / scale
                y2 = (y_center_unpad + height / 2) / scale
                
                # Clip to image bounds
                x1 = max(0, min(x1, img_width))
                y1 = max(0, min(y1, img_height))
                x2 = max(0, min(x2, img_width))
                y2 = max(0, min(y2, img_height))
                
                # Only add if box is valid
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(confidence)
                    class_ids.append(class_id)
    elif num_features == 85:
        # Older format: [x_center, y_center, width, height, obj_conf, class_probs...]
        for pred in predictions:
            x_center, y_center, width, height = pred[:4]
            obj_conf = pred[4]
            class_probs = pred[5:]
            
            # Get class with highest probability
            class_id = np.argmax(class_probs)
            class_conf = class_probs[class_id]
            
            # Combined confidence
            confidence = obj_conf * class_conf
            
            if confidence > conf_threshold:
                # Convert from center format to xyxy format
                x1 = (x_center - width / 2) * img_width
                y1 = (y_center - height / 2) * img_height
                x2 = (x_center + width / 2) * img_width
                y2 = (y_center + height / 2) * img_height
                
                boxes.append([x1, y1, x2, y2])
                scores.append(confidence)
                class_ids.append(class_id)
    else:
        raise ValueError(f"Unexpected number of features: {num_features}. Expected 84 or 85.")
    
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    class_ids = np.array(class_ids)
    
    # Apply Non-Maximum Suppression
    indices = nms(boxes, scores, iou_threshold)
    
    return boxes[indices], scores[indices], class_ids[indices]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """
    Non-Maximum Suppression.
    
    Args:
        boxes: Bounding boxes in [x1, y1, x2, y2] format
        scores: Confidence scores
        iou_threshold: IoU threshold
        
    Returns:
        Indices of boxes to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)
    
    # Calculate areas
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    
    # Sort by score (descending)
    order = scores.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        # Take the box with highest score
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # Calculate IoU with remaining boxes
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        
        union = areas[i] + areas[order[1:]] - intersection
        iou = intersection / union
        
        # Keep boxes with IoU < threshold
        order = order[1:][iou < iou_threshold]
    
    return np.array(keep)


def get_coco_class_names() -> list:
    """Get COCO dataset class names."""
    return [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]

