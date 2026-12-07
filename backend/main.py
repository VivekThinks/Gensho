import os
import time
from contextlib import asynccontextmanager
from io import BytesIO

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import db
from .agent import research_series
from .bubbles import background_flatness, group_into_bubbles
from .render import render_translations, to_data_url
from .translate import TranslationError, translate_bubbles

# Holds the OCR model so it is loaded once, not on every request
models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Imported here so /upload still works even if PaddleOCR isn't installed
    from paddleocr import PaddleOCR

    print("Loading Korean OCR model...")
    # The document preprocessing steps are meant for photographed paper and
    # they warp flat artwork, which makes the returned boxes miss the text.
    models["ocr"] = PaddleOCR(
        lang="korean",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    print("OCR model ready.")
    yield
    models.clear()


app = FastAPI(
    title="Gensho API",
    description="AI-powered manhwa translation agent",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Gensho!",
        "status": "running"
    }


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


async def read_valid_image(file: UploadFile) -> tuple[Image.Image, str]:
    """Validate an upload and return (PIL image, filename)."""
    filename = file.filename or ""
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file extension.")

    contents = await file.read()

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB.",
        )

    try:
        Image.open(BytesIO(contents)).verify()
        image = Image.open(BytesIO(contents))  # verify() invalidates the first handle
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image.",
        )

    return image, filename


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    image, filename = await read_valid_image(file)

    return {
        "message": "Image uploaded successfully!",
        "filename": filename,
        "format": image.format,
        "width": image.width,
        "height": image.height,
        "status": "ready",
    }


def run_ocr(image: Image.Image, min_confidence: float) -> list[dict]:
    """Run PaddleOCR on a PIL image and return a clean list of text lines."""
    # PaddleOCR expects a BGR numpy array (OpenCV style)
    rgb = np.array(image.convert("RGB"))
    gray = np.array(image.convert("L"))
    bgr = rgb[:, :, ::-1]

    detections = []
    for result in models["ocr"].predict(bgr):
        for text, score, box in zip(
            result["rec_texts"], result["rec_scores"], result["rec_boxes"]
        ):
            if float(score) < min_confidence or not text.strip():
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            detections.append(
                {
                    "text": text,
                    "confidence": round(float(score), 4),
                    "box": [x1, y1, x2, y2],
                    "flatness": round(background_flatness(gray, [x1, y1, x2, y2]), 3),
                }
            )

    # Reading order for vertical-scroll manhwa: top to bottom, then left to right
    detections.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return detections


@app.post("/ocr")
async def ocr_image(
    file: UploadFile = File(...),
    min_confidence: float = 0.5,
    min_flatness: float = 0.6,
    translate: bool = True,
    series: str | None = None,
):
    if "ocr" not in models:
        raise HTTPException(status_code=503, detail="OCR model is not loaded.")

    request_started = time.perf_counter()
    image, filename = await read_valid_image(file)

    # OCR is CPU-heavy and blocking, so keep it off the event loop
    ocr_started = time.perf_counter()
    detections = await run_in_threadpool(run_ocr, image, min_confidence)
    print(f"[ocr] {len(detections)} line(s) in {time.perf_counter() - ocr_started:.1f}s")

    # Keep dialogue (flat background), skip sound effects and art text
    kept = [d for d in detections if d["flatness"] >= min_flatness]
    skipped = [d for d in detections if d["flatness"] < min_flatness]

    bubbles = group_into_bubbles(kept)

    # Translate all bubbles on the page in one request. If it fails we still
    # return the OCR result and report the problem, instead of a hard error.
    translation_error = None
    cache_hit = False
    for bubble in bubbles:
        bubble["translation"] = None
    if translate and bubbles:
        series_profile = db.get_series(series) if series else None
        # Fake mock output must never be saved as if it were a real translation
        use_cache = os.getenv("MOCK_TRANSLATION", "0") != "1"
        key = db.cache_key(bubbles, series_profile)
        translations = db.cache_get(key) if use_cache else None
        if translations is not None:
            cache_hit = True
            print(f"[cache] hit for {filename}")
        else:
            try:
                translations = await run_in_threadpool(
                    translate_bubbles, bubbles, image, series_profile
                )
                if use_cache:
                    db.cache_put(key, translations)
            except TranslationError as error:
                translation_error = str(error)
        for bubble in bubbles:
            bubble["translation"] = (translations or {}).get(bubble["id"])

    # Erase the Korean and letter the English into each translated bubble
    rendered_image = None
    if any(bubble["translation"] for bubble in bubbles):
        rendered = await run_in_threadpool(render_translations, image, bubbles)
        rendered_image = to_data_url(rendered)

    print(f"[total] {time.perf_counter() - request_started:.1f}s for {filename}")

    return {
        "filename": filename,
        "width": image.width,
        "height": image.height,
        "count": len(bubbles),
        "bubbles": bubbles,
        "skipped": skipped,
        "translation_error": translation_error,
        "cache_hit": cache_hit,
        "rendered_image": rendered_image,
    }


class TermBody(BaseModel):
    term: str
    hint: str


@app.post("/series/{name}/research")
async def research(name: str):
    """Run the research agent for a series and save what it finds."""
    started = time.perf_counter()
    try:
        result = await run_in_threadpool(research_series, name)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:  # missing key, API outage...
        raise HTTPException(status_code=502, detail=f"Research failed: {str(error)[:200]}")
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


@app.get("/series/{name}")
def get_series(name: str):
    profile = db.get_series(name)
    if profile is None:
        raise HTTPException(status_code=404, detail="No profile for that series yet.")
    return profile


@app.put("/series/{name}/glossary")
def put_term(name: str, body: TermBody):
    """Add or fix a glossary term by hand. The agent won't overwrite it later."""
    if not body.term.strip() or not body.hint.strip():
        raise HTTPException(status_code=400, detail="Term and hint can't be empty.")
    db.set_term(name, body.term, body.hint)
    return db.get_series(name)


@app.delete("/series/{name}/glossary/{term}")
def remove_term(name: str, term: str):
    if not db.delete_term(name, term):
        raise HTTPException(status_code=404, detail="Term not found.")
    return db.get_series(name)