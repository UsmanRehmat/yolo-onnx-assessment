# YOLO ONNX Assessment

This project provides a complete pipeline for YOLO11 model inference, PyTorch to ONNX conversion, and validation.

## Project Structure

```
yolo-onnx-assessment/
├── src/
│   ├── __init__.py
│   ├── main.py                   # Main orchestration script
│   ├── pytorch_inference.py      # PyTorch inference
│   ├── onnx_converter.py         # ONNX conversion
│   ├── onnx_inference.py         # ONNX inference
│   ├── comparison.py             # IoU comparison
│   └── utils/
│       ├── __init__.py
│       ├── image_loader.py       # Image loading utilities
│       └── visualization.py     # Visualization utilities
├── models/                       # Model files directory
│   └── README.md
├── images/                       # Input images directory
│   └── README.md
├── outputs/                      # Output results (generated)
├── venv/                         # Virtual environment (generated)
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

### 1. Virtual Environment (Already Created)

```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows
```

### 2. Dependencies (Already Installed)

```bash
pip install -r requirements.txt
```

### 3. Model and Image Files

Place your files in the respective folders:

- `models/yolo11n.pt` - YOLO11 nano model (will be auto-downloaded by Ultralytics if not present)
- `images/image.png` - Test image

The model will be automatically downloaded by Ultralytics when you first run the script if it's not present in the `models/` folder.

## Usage

### Complete Pipeline (All Steps)

```bash
# Activate virtual environment first
source venv/bin/activate

# Run with default paths (models/yolo11n.pt and images/image.png)
python -m src.main

# Or specify custom paths
python -m src.main --model models/yolo11n.pt --image images/image.png
```

### Custom Parameters

```bash
python -m src.main \
    --model models/yolo11n.pt \
    --image images/image.png \
    --conf 0.3 \
    --iou 0.5 \
    --output-dir outputs
```

### Skip Steps

```bash
# Skip ONNX conversion (use existing ONNX model)
python -m src.main --skip-conversion --onnx-model models/yolo11n.onnx

# Skip comparison step
python -m src.main --skip-comparison
```

### Individual Steps

#### PyTorch Inference Only

```python
from src.pytorch_inference import run_pytorch_inference

results = run_pytorch_inference(
    model_path="models/yolo11n.pt",
    image_path="images/image.png",
    conf_threshold=0.25,
    iou_threshold=0.45
)
```

#### ONNX Conversion Only

```python
from src.onnx_converter import convert_to_onnx

onnx_path = convert_to_onnx(
    model_path="models/yolo11n.pt",
    output_path="models/yolo11n.onnx"
)
```

#### ONNX Inference Only

```python
from src.onnx_inference import run_onnx_inference

results = run_onnx_inference(
    model_path="models/yolo11n.onnx",
    image_path="images/image.png",
    conf_threshold=0.25,
    iou_threshold=0.45
)
```

#### Comparison

```python
from src.comparison import compare_results

comparison = compare_results(
    pytorch_results=pytorch_results,
    onnx_results=onnx_results,
    image_path="images/image.png"
)
```

## Output Files

All results are saved in the `outputs/` directory:

- `pytorch_detections.png` - PyTorch inference results with bounding boxes
- `onnx_detections.png` - ONNX inference results with bounding boxes
- `comparison.png` - Side-by-side comparison visualization
- `yolo11n.onnx` - Converted ONNX model (saved in `models/` folder)

## Features

- ✅ PyTorch YOLO inference
- ✅ ONNX model conversion
- ✅ ONNX inference with onnxruntime
- ✅ IoU-based comparison between PyTorch and ONNX results
- ✅ Visualization utilities with bounding boxes and labels
- ✅ Console logging with detailed information
- ✅ Structured project layout with separate folders
- ✅ Error handling and validation

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Ultralytics YOLO 8.0+
- ONNX Runtime 1.15+
- NumPy, Pillow, Matplotlib

## Installed Packages

All dependencies have been installed in the virtual environment:

- torch 2.9.1
- torchvision 0.24.1
- ultralytics 8.3.235
- onnx 1.20.0
- onnxruntime 1.23.2
- pillow 12.0.0
- numpy 2.2.6
- matplotlib 3.10.7

## Notes

- The model will be automatically downloaded on first run if `models/yolo11n.pt` doesn't exist
- ONNX conversion may take a few minutes
- GPU support is automatically detected if available
- All models are saved in the `models/` folder
- All input images should be placed in the `images/` folder
- Output results are saved in the `outputs/` folder

## Quick Start

1. Place your test image in `images/image.png`
2. Activate virtual environment: `source venv/bin/activate`
3. Run: `python -m src.main`
4. Check results in `outputs/` folder
