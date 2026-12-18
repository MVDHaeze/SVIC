import io
import os
from contextlib import asynccontextmanager
from typing import List

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from src.common import get_device, load_model, val_tf

MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "5"))
MAX_FILES = int(os.getenv("MAX_FILES", "10"))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", str(25_000_000)))  # ~5000x5000
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "GIF", "WEBP"}

MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
# Request body cap: all files + a little overhead for multipart boundaries
MAX_REQUEST_BYTES = MAX_FILE_BYTES * MAX_FILES + 64 * 1024

Image.MAX_IMAGE_PIXELS = MAX_PIXELS  # Pillow warns above this, errors above 2x

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["device"] = get_device()
    state["model"] = load_model(state["device"])
    yield
    state.clear()


app = FastAPI(title="Hot dog classifier", lifespan=lifespan)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Fast rejection based on the Content-Length header."""
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_REQUEST_BYTES:
        return JSONResponse(
            status_code=413,
            content={
                "detail": f"Request too large (max {MAX_REQUEST_BYTES // (1024 * 1024)} MB)"
            },
        )
    return await call_next(request)


def read_limited(file: UploadFile) -> bytes:
    """Read an upload in chunks and abort as soon as it exceeds the limit."""
    chunks, size = [], 0
    while chunk := file.file.read(64 * 1024):
        size += len(chunk)
        if size > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"'{file.filename}' exceeds the {MAX_FILE_MB:g} MB limit",
            )
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(status_code=400, detail=f"'{file.filename}' is empty")
    return b"".join(chunks)


def classify(file: UploadFile) -> dict:
    data = read_limited(file)
    name = file.filename

    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=415,
                detail=f"'{name}': unsupported format {img.format}. "
                f"Allowed: {', '.join(sorted(ALLOWED_FORMATS))}",
            )
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(
                status_code=413,
                detail=f"'{name}': image too large ({img.width}x{img.height} px)",
            )
        img = img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail=f"'{name}' is not a valid image")

    x = val_tf(img).unsqueeze(0).to(state["device"])
    with torch.inference_mode():
        prob_other = torch.sigmoid(state["model"](x)).item()

    is_other = prob_other > 0.5
    return {
        "filename": name,
        "label": "other" if is_other else "hot dog",
        "confidence": round(prob_other if is_other else 1 - prob_other, 4),
        "prob_hot_dog": round(1 - prob_other, 4),
    }


@app.get("/health")
def health():
    return {"status": "ok", "device": str(state["device"])}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    return classify(file)


@app.post("/predict/batch")
def predict_batch(files: List[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"Too many files (max {MAX_FILES})")
    return [classify(f) for f in files]
