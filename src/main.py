"""Main script to run complete YOLO ONNX assessment pipeline"""

import argparse
from pathlib import Path
import sys

from .pytorch_inference import run_pytorch_inference
from .onnx_converter import convert_to_onnx
from .onnx_inference import run_onnx_inference
from .comparison import compare_results


def main():
    """Main entry point for the assessment pipeline."""
    parser = argparse.ArgumentParser(
        description="YOLO ONNX Assessment - Complete inference pipeline"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolo11n.pt",
        help="Path to YOLO PyTorch model (.pt file)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="images/image.png",
        help="Path to input image"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for results"
    )
    parser.add_argument(
        "--skip-conversion",
        action="store_true",
        help="Skip ONNX conversion (use existing ONNX model)"
    )
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Skip comparison step"
    )
    parser.add_argument(
        "--onnx-model",
        type=str,
        default=None,
        help="Path to existing ONNX model (if skipping conversion)"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    model_path = Path(args.model)
    image_path = Path(args.image)
    
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("=" * 60)
    print("YOLO ONNX Assessment Pipeline")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print(f"Output directory: {output_dir}")
    print(f"Confidence threshold: {args.conf}")
    print(f"IoU threshold: {args.iou}")
    
    # Step 1: PyTorch Inference
    print("\n" + "=" * 60)
    print("STEP 1: PyTorch Inference")
    print("=" * 60)
    pytorch_results = run_pytorch_inference(
        model_path=str(model_path),
        image_path=str(image_path),
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        save_output=True,
        output_dir=str(output_dir)
    )
    
    # Step 2: ONNX Conversion
    onnx_model_path = None
    if not args.skip_conversion:
        print("\n" + "=" * 60)
        print("STEP 2: ONNX Conversion")
        print("=" * 60)
        # Save ONNX model in models folder
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True, parents=True)
        onnx_output_path = models_dir / f"{model_path.stem}.onnx"
        onnx_model_path = convert_to_onnx(
            model_path=str(model_path),
            output_path=str(onnx_output_path)
        )
    else:
        if args.onnx_model:
            onnx_model_path = args.onnx_model
        else:
            # Try to find ONNX model in same directory as PyTorch model
            potential_onnx = model_path.parent / f"{model_path.stem}.onnx"
            if potential_onnx.exists():
                onnx_model_path = str(potential_onnx)
            else:
                print("Error: No ONNX model specified and none found!")
                sys.exit(1)
    
    # Step 3: ONNX Inference
    print("\n" + "=" * 60)
    print("STEP 3: ONNX Inference")
    print("=" * 60)
    onnx_results = run_onnx_inference(
        model_path=onnx_model_path,
        image_path=str(image_path),
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        save_output=True,
        output_dir=str(output_dir)
    )
    
    # Step 4: Comparison (Optional)
    if not args.skip_comparison:
        print("\n" + "=" * 60)
        print("STEP 4: Comparison")
        print("=" * 60)
        comparison_results = compare_results(
            pytorch_results=pytorch_results,
            onnx_results=onnx_results,
            image_path=str(image_path),
            iou_threshold=args.iou,
            save_comparison=True,
            output_dir=str(output_dir)
        )
        
        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)
        print(f"PyTorch detections: {comparison_results['num_pytorch_detections']}")
        print(f"ONNX detections: {comparison_results['num_onnx_detections']}")
        print(f"Matched detections: {comparison_results['num_matched']}")
        if comparison_results['num_matched'] > 0:
            print(f"Mean IoU: {comparison_results['mean_iou']:.4f}")
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

