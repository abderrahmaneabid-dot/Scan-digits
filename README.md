# ScanDigit

Multi-digit handwritten number recognition pipeline combining **OpenCV** contour segmentation, a compact **PyTorch CNN**, a **FastAPI** inference service, and a minimalist **React + Vite** optical inspection interface.

Built to move beyond single-digit MNIST demos: upload a real photo of handwritten numbers or draw separated digits on the built-in pad, inspect the binarized mask and 28×28 centered tensor crops, and examine per-digit Softmax probability distributions.

## Features

- **Auto-polarity binarization:** Detects dark-on-light paper photos versus light-on-dark captures from border luminance, switching between **Otsu** thresholding (uniform backgrounds) and **Adaptive Gaussian** thresholding (uneven lighting and shadows).
- **Reading-order segmentation:** Filters noise contours, groups bounding boxes into horizontal lines using median height thresholds, and sorts digits left-to-right, top-to-bottom.
- **MNIST-aligned crop normalization:** Preserves aspect ratio inside a 20×20 box (keeping narrow digits like `1` intact), pads to 28×28, normalizes dim anti-aliased strokes, and shifts the digit by its **center of mass** to `(14, 14)`.
- **Data-augmented PyTorch CNN:** `ScanDigitCNN` trained with `RandomAffine` transformations (rotation, translation, scaling) for better resilience on tilted or off-center real handwriting.
- **Optical inspection UI:** Swiss light editorial interface with an interactive drawing pad (undo/clear), drag-and-drop upload, Original/Binary SVG overlay switcher, clickable 28×28 CNN input crops, low-confidence flags (`< 70%`), and a 10-class Softmax probability ledger.

## Project Structure

```text
scandigit/
├── backend/
│   ├── requirements.txt    # Python dependencies
│   ├── model.py            # ScanDigitCNN architecture & MNIST normalization constants
│   ├── train.py            # CPU training loop with RandomAffine augmentation
│   ├── segment.py          # OpenCV preprocessing, sorting & 28×28 center-of-mass cropping
│   └── main.py             # FastAPI server (GET /health, POST /predict)
└── web/
    ├── index.html          # App entry & IBM Plex font imports
    └── src/
        ├── index.css       # Light editorial CSS tokens & layout
        ├── App.jsx         # Canvas pad, upload dropzone, SVG overlay & ledger
        └── main.jsx        # React mount point
```

## Pipeline

1. **Capture / Upload:** Image is sent as `multipart/form-data` from React to `POST /predict`.
2. **OpenCV Segmentation:** Downscales images above `1200px`, converts to grayscale, applies Gaussian blur, binarizes (`light/otsu`, `light/adaptive`, `dark/otsu`, or `dark/adaptive`), closes small stroke gaps, extracts external contours, and sorts boxes in reading order.
3. **PyTorch Inference:** Crops are normalized with `MNIST_MEAN = 0.1307` and `MNIST_STD = 0.3081`, stacked into a single batch tensor, and passed through `ScanDigitCNN` with `Softmax`.
4. **Inspection:** Returns the full predicted string, latency in milliseconds, preprocessed overlays, base64 28×28 crops, bounding boxes, and full class probabilities.

## Model Details

| Parameter            | Value                                                                                                                              |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Architecture         | 2× (`Conv2d` + `ReLU` + `MaxPool2d`) + `BatchNorm2d` + `Dropout2d(0.20)` + `Linear(3136→128)` + `Dropout(0.30)` + `Linear(128→10)` |
| Input tensor         | `(N, 1, 28, 28)` float32, normalized with mean `0.1307`, std `0.3081`                                                              |
| Trainable parameters | `421,770`                                                                                                                          |
| Dataset              | MNIST (`60,000` train / `10,000` test)                                                                                             |
| Augmentation         | `RandomAffine(degrees=12, translate=(0.10, 0.10), scale=(0.88, 1.12))`                                                             |
| Optimizer & Schedule | `Adam (lr=1e-3)` + `CosineAnnealingLR`                                                                                             |
| Epochs / Batch Size  | `8` epochs, batch size `128` (`CrossEntropyLoss`)                                                                                  |

## Getting Started

### Prerequisites

- Python 3.10+ (3.12 recommended on Windows for smooth PyTorch wheel compatibility)
- Node.js 18+ and npm

### 1. Backend Setup & Training

```bash
cd backend
python -m venv .venv

# Windows (Git Bash)
source .venv/Scripts/activate
# Linux / macOS
# source .venv/bin/activate

# Install CPU-only PyTorch wheel first
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt

# Train model and generate scandigit_cnn.pt (~2–3 min on CPU)
python train.py

# Start FastAPI server
uvicorn main:app --reload --port 8000
```

### 2. Frontend Setup

In a second terminal:

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. The status indicator in the top-right corner confirms connection to `http://127.0.0.1:8000/health`.

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "model": "scandigit-cnn-v1",
  "device": "cpu"
}
```

### `POST /predict`

Accepts a `multipart/form-data` request with a single `file` field (`PNG`, `JPG`, or `WebP`).

```json
{
  "sequence": "4821",
  "image_width": 900,
  "image_height": 300,
  "original_b64": "data:image/png;base64,...",
  "binary_b64": "data:image/png;base64,...",
  "preprocess_mode": "light/otsu",
  "latency_ms": 18.4,
  "mean_confidence": 0.9912,
  "digits": [
    {
      "index": 0,
      "digit": 4,
      "confidence": 0.9942,
      "bbox": { "x": 120, "y": 80, "w": 64, "h": 110 },
      "crop_b64": "data:image/png;base64,...",
      "top3": [
        { "digit": 4, "prob": 0.9942 },
        { "digit": 9, "prob": 0.0041 },
        { "digit": 7, "prob": 0.0009 }
      ],
      "probs": [
        0.0001, 0.0001, 0.0002, 0.0001, 0.9942, 0.0001, 0.0001, 0.0009, 0.0001,
        0.0041
      ]
    }
  ]
}
```

## Limitations & Next Steps

- Touching or overlapping digits merge into a single contour; vertical projection splitting would address connected strokes.
- Training on real handwritten samples beyond MNIST (or fine-tuning with EMNIST / custom ink noise) improves edge-case accuracy on digits like `1` and `7`.

## Author

Abderrahmane Abid — [GitHub](https://github.com/abderrahmaneabid-dot)
