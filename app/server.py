"""FastAPI app: upload an image, get it back with e-scooters boxed."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .detector import DEFAULT_CONFIDENCE, DEFAULT_PROMPTS, Detector, ModelUnavailable
from .render import annotate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_EDGE = 1600  # inference and the returned preview both work at this size
STATIC_DIR = Path(__file__).parent / "static"

detector = Detector()


@asynccontextmanager
async def lifespan(_: FastAPI):
    detector.preload()
    yield


app = FastAPI(title="E-scooter detection", lifespan=lifespan)


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": detector.status,
        "default_prompts": list(DEFAULT_PROMPTS),
        "default_confidence": DEFAULT_CONFIDENCE,
    }


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    prompts: str = Form(""),
    confidence: float = Form(DEFAULT_CONFIDENCE),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image exceeds {MAX_UPLOAD_BYTES // 1024 // 1024} MB")

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(415, "not a readable image file") from exc

    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > MAX_EDGE:
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)

    prompt_list = [p.strip() for p in prompts.split(",") if p.strip()] or list(DEFAULT_PROMPTS)
    confidence = min(max(confidence, 0.01), 0.95)

    try:
        detections = await asyncio.to_thread(detector.detect, image, prompt_list, confidence)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc

    annotated = annotate(image, detections, prompt_list)
    buffer = io.BytesIO()
    annotated.save(buffer, "JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode()

    return {
        "detections": [d.as_dict() for d in detections],
        "prompts": prompt_list,
        "confidence": confidence,
        "width": annotated.width,
        "height": annotated.height,
        "image": f"data:image/jpeg;base64,{encoded}",
    }


# Mounted last so the /api routes above win.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
