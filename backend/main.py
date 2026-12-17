from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch
import torch.nn.functional as F

from model import MNIST_MEAN, MNIST_STD, ScanDigitCNN
from segment import segment_digits

MODEL_PATH = Path(__file__).parent / "scandigit_cnn.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state: dict = {"model": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model weights missing at {MODEL_PATH}. Run python train.py first.")
    model = ScanDigitCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    state["model"] = model
    yield
    state["model"] = None


app = FastAPI(title="ScanDigit API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok" if state["model"] is not None else "unloaded",
        "model": "scandigit-cnn-v1",
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        seg = segment_digits(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    crops = seg["crops"]
    digits_out = []

    if crops:
        batch = np.stack([c["tensor"] for c in crops], axis=0)
        x = torch.from_numpy(batch).to(DEVICE)
        x = (x - MNIST_MEAN) / MNIST_STD

        with torch.no_grad():
            probs_batch = F.softmax(state["model"](x), dim=1).cpu().numpy()

        for idx, (crop, probs) in enumerate(zip(crops, probs_batch)):
            order = np.argsort(probs)[::-1]
            top_digit = int(order[0])
            top_prob = float(probs[top_digit])
            digits_out.append({
                "index": idx,
                "digit": top_digit,
                "confidence": round(top_prob, 4),
                "bbox": crop["bbox"],
                "crop_b64": crop["crop_b64"],
                "top3": [
                    {"digit": int(d), "prob": round(float(probs[d]), 4)}
                    for d in order[:3]
                ],
                "probs": [round(float(p), 4) for p in probs],
            })

    latency_ms = (time.perf_counter() - t0) * 1000.0
    sequence = "".join(str(d["digit"]) for d in digits_out)
    mean_conf = (
        round(sum(d["confidence"] for d in digits_out) / len(digits_out), 4)
        if digits_out
        else 0.0
    )

    return {
        "sequence": sequence,
        "image_width": seg["image_width"],
        "image_height": seg["image_height"],
        "original_b64": seg["original_b64"],
        "binary_b64": seg["binary_b64"],
        "preprocess_mode": seg["preprocess_mode"],
        "latency_ms": round(latency_ms, 1),
        "mean_confidence": mean_conf,
        "digits": digits_out,
    }