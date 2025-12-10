"""ONNX model conversion from PyTorch YOLO"""

from ultralytics import YOLO
from pathlib import Path


def convert_to_onnx(
    model_path: str,
    output_path: str = None,
    imgsz: int = 640,
    simplify: bool = True,
    opset: int = 12
) -> str:
    """
    Convert YOLO PyTorch model to ONNX format.
    
    Args:
        model_path: Path to input YOLO model (.pt)
        output_path: Path for output ONNX model (optional)
        imgsz: Image size for export (default: 640)
        simplify: Whether to simplify ONNX model
        opset: ONNX opset version
        
    Returns:
        Path to the converted ONNX model
    """
    print(f"\n{'='*60}")
    print("Converting PyTorch Model to ONNX")
    print(f"{'='*60}")
    
    # Load model
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    print(f"Model loaded successfully!")
    
    # Determine output path
    if output_path is None:
        input_path = Path(model_path)
        output_path = str(input_path.parent / f"{input_path.stem}.onnx")
    
    print(f"\nExport settings:")
    print(f"  Output path: {output_path}")
    print(f"  Image size: {imgsz}")
    print(f"  Opset version: {opset}")
    print(f"  Simplify: {simplify}")
    
    # Export to ONNX
    print(f"\nExporting to ONNX...")
    try:
        # Export with dynamic=False to get fixed output shapes (better for inference)
        # This exports the raw output format [batch, 84, 8400] without NMS
        model.export(
            format='onnx',
            imgsz=imgsz,
            simplify=simplify,
            opset=opset,
            dynamic=False,  # Use fixed input/output shapes
            verbose=True
        )
        
        # The export method saves to a default location, so we need to find it
        # Ultralytics saves to the same directory as the input model
        input_path = Path(model_path)
        default_onnx_path = input_path.parent / f"{input_path.stem}.onnx"
        
        # Move to desired location if different
        if str(default_onnx_path) != output_path:
            import shutil
            shutil.move(str(default_onnx_path), output_path)
        
        print(f"\n✓ ONNX model successfully exported to: {output_path}")
        
        # Verify the file exists
        if Path(output_path).exists():
            file_size = Path(output_path).stat().st_size / (1024 * 1024)  # MB
            print(f"  File size: {file_size:.2f} MB")
        
        return output_path
        
    except Exception as e:
        print(f"\n✗ Error during ONNX export: {e}")
        raise

