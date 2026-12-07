import os
import threading
import time
from pathlib import Path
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
from .ocr_utils import scale_box, shrink_for_ocr
from .bubbles import (
    background_flatness,
    group_into_bubbles,
    hangul_count,
    is_sound_effect,
    merge_row_fragments,
)
from .render import render_translations, to_data_url
from .translate import TranslationError, translate_bubbles

# Holds the OCR model so it is loaded once, not on every request
models = {}

# Pages wider than this are shrunk before OCR (0 = never shrink). Big images are the
# slowest part of a page, and the text reads just as well at this width.
OCR_MAX_WIDTH = int(os.getenv("OCR_MAX_WIDTH", "1000"))

# Only one page can use the OCR model at a time. Other pages wait here, but their
# translation step can still run while another page is being read.
ocr_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Imported here so /upload still works even if PaddleOCR isn't installed
    from paddleocr import PaddleOCR

    print("Loading Korean OCR model...")
    # The document preprocessing steps are meant for photographed paper and
    # they warp flat artwork, which makes the returned boxes miss the text.
    ocr_options = dict(
        lang="korean",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    # Optional speed experiment: OCR_DET_MODEL=PP-OCRv5_mobile_det in backend/.env
    # swaps in the lighter text-detection model (faster, check the bubble counts)
    if os.getenv("OCR_DET_MODEL"):
        ocr_options["text_detection_model_name"] = os.getenv("OCR_DET_MODEL")
    models["ocr"] = PaddleOCR(**ocr_options)
    # The very first OCR call is slow (the engine sets itself up). Do that here, with
    # a throwaway image, so the first real page isn't the one that pays for it.
    from PIL import ImageDraw

    warmup = Image.new("RGB", (700, 300), "white")
    ImageDraw.Draw(warmup).text((40, 120), "warm up 123 hello", fill="black")
    models["ocr"].predict(np.array(warmup)[:, :, ::-1])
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
    # Boxes are found on a shrunken copy, then mapped back to the original pixels
    small, factor = shrink_for_ocr(image, OCR_MAX_WIDTH)

    # PaddleOCR expects a BGR numpy array (OpenCV style)
    bgr = np.array(small.convert("RGB"))[:, :, ::-1]
    gray = np.array(image.convert("L"))  # flatness is measured on the full-size page

    detections = []
    with ocr_lock:
        results = list(models["ocr"].predict(bgr))
    for result in results:
        for text, score, box in zip(
            result["rec_texts"], result["rec_scores"], result["rec_boxes"]
        ):
            if float(score) < min_confidence or not text.strip():
                continue
            box = scale_box([int(v) for v in box], factor, image.width, image.height)
            x1, y1, x2, y2 = box
            detections.append(
                {
                    "text": text,
                    "confidence": round(float(score), 4),
                    "box": box,
                    "flatness": round(background_flatness(gray, [x1, y1, x2, y2]), 3),
                }
            )

    # Reading order for vertical-scroll manhwa: top to bottom, then left to right
    detections.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return detections


DEBUG_DIR = Path(__file__).parent / "debug_pages"  # used only when SAVE_PAGES=1
ART_ID_OFFSET = 1000  # keeps caption ids apart from speech-bubble ids
MAX_ART_TEXTS = 12  # cap so a busy action page can't bloat the request


def _hangul_count(text: str) -> int:
    return sum("\uac00" <= ch <= "\ud7a3" for ch in text)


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
    page_stamp = f"{int(time.time() * 1000)}"
    if os.getenv("SAVE_PAGES", "0") == "1":  # debugging aid: keep the originals
        DEBUG_DIR.mkdir(exist_ok=True)
        image.convert("RGB").save(DEBUG_DIR / f"{page_stamp}_original.jpg", quality=95)

    # OCR is CPU-heavy and blocking, so keep it off the event loop
    ocr_started = time.perf_counter()
    detections = await run_in_threadpool(run_ocr, image, min_confidence)
    print(f"[ocr] {len(detections)} line(s) in {time.perf_counter() - ocr_started:.1f}s")

    # Big sound-effect lettering is set aside first: it is never grouped with
    # dialogue, translated or painted over
    effects = [d for d in detections if is_sound_effect(d)]
    detections = [d for d in detections if not is_sound_effect(d)]

    # Keep dialogue (flat background), skip art text
    kept = [d for d in detections if d["flatness"] >= min_flatness]
    skipped = [d for d in detections if d["flatness"] < min_flatness]

    bubbles = group_into_bubbles(kept)
    bubbles = merge_row_fragments(bubbles, np.array(image.convert("L")))
    # Logos and watermarks read as Latin letters (BALENCIAGA...): not Korean, never sent
    for b in bubbles:
        if hangul_count(b["text"]) == 0:
            print(f"[detect] ignored (no Korean) {b['text']!r} box={b['box']}")
    bubbles = [b for b in bubbles if hangul_count(b["text"]) > 0]
    for index, b in enumerate(bubbles, start=1):
        b["id"] = index

    # Text drawn straight onto the artwork: could be a sound effect, or narration /
    # a caption that matters for the story. The model decides which (it returns an
    # empty string for sound effects), in the same request, so this costs no extra call.
    gray_page = np.array(image.convert("L"))
    art_groups = merge_row_fragments(group_into_bubbles(skipped), gray_page)
    art = [a for a in art_groups if hangul_count(a["text"]) >= 3][:MAX_ART_TEXTS]

    # One line per piece of text, so it is clear why something was or was not translated
    for d in effects:
        print(f"[detect] SOUND-EFFECT {d['text']!r} box={d['box']} (left alone)")
    for b in bubbles:
        print(f"[detect] BUBBLE {b['text']!r} box={b['box']}")
    for a in art_groups:
        verdict = "CAPTION" if a in art else "dropped (under 3 Korean letters)"
        print(f"[detect] {verdict} {a['text']!r} box={a['box']}")
    for d in skipped:
        print(f"[detect] low-flatness piece {d['text']!r} box={d['box']} flat={d['flatness']}")
    for a in art:
        a["id"] += ART_ID_OFFSET
        a["art"] = True

    # Translate all bubbles on the page in one request. If it fails we still
    # return the OCR result and report the problem, instead of a hard error.
    translation_error = None
    cache_hit = False
    everything = bubbles + art  # one request, one cache entry, one render pass
    for bubble in everything:
        bubble["translation"] = None
    if translate and everything:
        series_profile = db.get_series(series) if series else None
        # Fake mock output must never be saved as if it were a real translation
        use_cache = (
            os.getenv("MOCK_TRANSLATION", "0") != "1"
            and os.getenv("GENSHO_CACHE", "1") != "0"  # GENSHO_CACHE=0 for fair benchmarks
        )
        key = db.cache_key(everything, series_profile)
        translations = db.cache_get(key) if use_cache else None
        if translations is not None:
            cache_hit = True
            print(f"[cache] hit for {filename}")
        else:
            try:
                translations = await run_in_threadpool(
                    translate_bubbles, everything, image, series_profile
                )
                if use_cache:
                    db.cache_put(key, translations)
            except TranslationError as error:
                translation_error = str(error)
        for bubble in everything:
            bubble["translation"] = (translations or {}).get(bubble["id"])

    # Erase the Korean and letter the English into each translated bubble
    rendered_image = None
    if any(bubble["translation"] for bubble in everything):
        rendered = await run_in_threadpool(render_translations, image, everything)
        rendered_image = to_data_url(rendered)
        if os.getenv("SAVE_PAGES", "0") == "1":
            rendered.convert("RGB").save(DEBUG_DIR / f"{page_stamp}_translated.jpg", quality=92)

    print(f"[total] {time.perf_counter() - request_started:.1f}s for {filename}")

    return {
        "filename": filename,
        "width": image.width,
        "height": image.height,
        "count": len(bubbles),
        "bubbles": bubbles,
        "skipped": [d for d in skipped if not any(d["box"] == b["box"] for b in art)] + effects,
        "art_text": art,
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