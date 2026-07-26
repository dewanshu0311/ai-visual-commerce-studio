"""
FastAPI Backend — AI Visual Commerce Studio

Endpoints:
  POST /generate  — Text-to-Product image generation (style-aware)
  POST /enhance   — Photo enhancement (BG removal + img2img)
  POST /batch     — Batch processing (CSV input → ZIP output)
  POST /score     — Standalone quality scoring
  GET  /health    — Health check (lightweight, no model loading)
  GET  /styles    — Available photography styles
  GET  /categories — Available product categories

Run with:
  python -m uvicorn main:app --host 0.0.0.0 --port 8047
"""

import base64
import io
import json
import logging
import os
import threading
import time
import zipfile
from collections import defaultdict, deque
from contextlib import contextmanager

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, UnidentifiedImageError

# ── Lightweight imports only (no model loading at import time) ──
from src.image_gen.styles import get_all_category_names, get_all_style_names, get_style_preset
from src.utils.vram import cleanup_vram

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Safety limits ──
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB
MAX_CSV_BYTES = 2 * 1024 * 1024  # 2MB
MAX_CSV_ROWS = 50  # Prevent OOM on batch
MAX_BATCH_DESCRIPTION_CHARS = 12000
MAX_PROMPT_CHARS = 1000
Image.MAX_IMAGE_PIXELS = 25_000_000  # Reject decompression-bomb scale images

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
ALLOWED_CSV_TYPES = {"text/csv", "application/csv", "application/vnd.ms-excel", "application/octet-stream"}

_allowed_origins_raw = os.getenv(
    "ALLOWED_ORIGINS",
    "http://127.0.0.1:8048,http://localhost:8048,http://127.0.0.1:7860,http://localhost:7860",
)
ALLOWED_ORIGINS = [origin.strip() for origin in _allowed_origins_raw.split(",") if origin.strip()] or ["*"]

API_KEY = os.getenv("AIVCS_API_KEY", "").strip()
DEBUG_EXCEPTIONS = os.getenv("DEBUG_EXCEPTIONS", "false").strip().lower() == "true"
RATE_LIMIT_WINDOW_SEC = max(1, int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60")))
RATE_LIMIT_MAX_REQUESTS = max(1, int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "12")))
HEAVY_ENDPOINT_MAX_CONCURRENCY = max(1, int(os.getenv("HEAVY_ENDPOINT_MAX_CONCURRENCY", "1")))

_rate_limit_lock = threading.Lock()
_request_history: dict[str, deque] = defaultdict(deque)
_heavy_request_semaphore = threading.BoundedSemaphore(HEAVY_ENDPOINT_MAX_CONCURRENCY)


# ═══════════════════════════════════════════════════════════════════
# App Setup
# ═══════════════════════════════════════════════════════════════════

app = FastAPI(
    title="AI Visual Commerce Studio",
    description="Multi-modal product asset generator with quality scoring",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ──

def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def _internal_error_detail(exc: Exception) -> str:
    """Return safe production-facing error messages unless debug is enabled."""
    return str(exc) if DEBUG_EXCEPTIONS else "Internal server error. Check server logs for details."


def _clean_text(value: str, field_name: str, max_chars: int = MAX_PROMPT_CHARS, allow_empty: bool = False) -> str:
    """Normalize inbound text fields and enforce practical size limits."""
    text = (value or "").strip()
    if not text and not allow_empty:
        raise HTTPException(status_code=400, detail=f"{field_name} must not be empty.")
    if len(text) > max_chars:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} exceeds max length of {max_chars} characters.",
        )
    return text


async def _read_limited_upload(upload: UploadFile, *, max_bytes: int, label: str, allowed_types: set[str] | None = None) -> bytes:
    """Read uploaded file bytes and enforce content-type and size limits."""
    if allowed_types and upload.content_type and upload.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported {label} content type: {upload.content_type}",
        )

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded {label} is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded {label} exceeds max size of {max_bytes // (1024 * 1024)}MB.",
        )
    return data


def _load_validated_image(image_bytes: bytes, label: str) -> Image.Image:
    """Parse uploaded bytes as a safe RGB image."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(image_bytes))
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {e}") from e


def _client_identifier(request: Request) -> str:
    """Best-effort client identity for simple in-memory rate limiting."""
    forwarded_for = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded_for:
        return forwarded_for
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, bucket: str = "heavy") -> None:
    """Simple in-memory sliding-window rate limit for costly endpoints."""
    now = time.monotonic()
    key = f"{bucket}:{_client_identifier(request)}"

    with _rate_limit_lock:
        timestamps = _request_history[key]
        while timestamps and (now - timestamps[0]) > RATE_LIMIT_WINDOW_SEC:
            timestamps.popleft()

        if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded. Max {RATE_LIMIT_MAX_REQUESTS} requests per "
                    f"{RATE_LIMIT_WINDOW_SEC} seconds for heavy endpoints."
                ),
            )

        timestamps.append(now)


def _validate_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """Protect heavy endpoints with optional API key auth when configured."""
    if not API_KEY:
        return

    bearer_token = None
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            bearer_token = parts[1].strip()

    if x_api_key == API_KEY or bearer_token == API_KEY:
        return

    raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def _protect_heavy_endpoint(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """Apply auth + rate limiting to expensive endpoints."""
    _validate_api_key(x_api_key, authorization)
    _enforce_rate_limit(request, bucket="heavy")


@contextmanager
def _acquire_heavy_slot():
    """Bound concurrent expensive generations to protect local machines."""
    acquired = _heavy_request_semaphore.acquire(blocking=False)
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail=(
                "Server is busy handling other generation requests. "
                "Please retry in a moment."
            ),
        )
    try:
        yield
    finally:
        _heavy_request_semaphore.release()


def _lazy_import_heavy_modules():
    """
    Import heavy model-dependent modules lazily, only when an endpoint
    actually needs them. This keeps /health and /styles fast.
    """
    from src.image_gen.generate import edit_image, generate_image
    from src.llm.prompt_engineering import (
        engineer_editing_prompt,
        engineer_enhancement_prompt,
        engineer_generation_prompt,
    )
    from src.preprocessing.background_removal import process_background
    from src.quality.clip_scoring import unload_clip
    from src.quality.orchestrator import compute_batch_summary, evaluate_image, evaluate_with_retry

    return {
        "engineer_generation_prompt": engineer_generation_prompt,
        "engineer_editing_prompt": engineer_editing_prompt,
        "engineer_enhancement_prompt": engineer_enhancement_prompt,
        "generate_image": generate_image,
        "edit_image": edit_image,
        "process_background": process_background,
        "evaluate_image": evaluate_image,
        "compute_batch_summary": compute_batch_summary,
        "evaluate_with_retry": evaluate_with_retry,
        "unload_clip": unload_clip,
    }


# Cache after first load
_modules = None


def _get_modules():
    global _modules
    if _modules is None:
        _modules = _lazy_import_heavy_modules()
    return _modules


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════


@app.get("/")
async def root():
    """Small root route so browsers do not see a confusing 404 at /."""
    return {
        "project": "AI Visual Commerce Studio",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "auth_required_for_heavy_endpoints": bool(API_KEY),
        "rate_limit": {
            "window_seconds": RATE_LIMIT_WINDOW_SEC,
            "max_requests": RATE_LIMIT_MAX_REQUESTS,
            "max_concurrency": HEAVY_ENDPOINT_MAX_CONCURRENCY,
        },
    }

@app.get("/health")
async def health():
    """Lightweight health check — does NOT trigger model loading."""
    return {"status": "ok", "project": "AI Visual Commerce Studio"}


@app.get("/styles")
async def list_styles():
    """Return available photography styles."""
    return {"styles": get_all_style_names()}


@app.get("/categories")
async def list_categories():
    """Return available product categories."""
    return {"categories": get_all_category_names()}


@app.post("/generate")
async def generate(
    request: Request,
    _: None = Depends(_protect_heavy_endpoint),
    prompt: str = Form(...),
    style: str = Form("Studio White"),
    category: str = Form("General"),
):
    """
    Text-to-Product: Engineer prompt → generate image → quality score.
    """
    try:
        # Validate before touching the model stack: a bad request should fail fast
        # instead of paying the multi-second lazy import of SD / Qwen / CLIP.
        prompt = _clean_text(prompt, "prompt")
        style = _clean_text(style, "style", max_chars=100, allow_empty=False)
        category = _clean_text(category, "category", max_chars=100, allow_empty=False)

        m = _get_modules()

        # 1. Engineer prompt with style context
        engineered = m["engineer_generation_prompt"](prompt, style=style, category=category)
        style_preset = get_style_preset(style)

        # 2. Generate image with retry-aware quality gating
        with _acquire_heavy_slot():
            img, scores = m["evaluate_with_retry"](
                m["generate_image"],
                engineered,
                evaluation_prompt=prompt,
                negative_prompt=style_preset["negative"],
            )

        return JSONResponse({
            "engineered_prompt": engineered,
            "image": pil_to_base64(img),
            "style": style,
            "quality": scores,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[/generate] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=_internal_error_detail(e)) from e


@app.post("/enhance")
async def enhance(
    request: Request,
    _: None = Depends(_protect_heavy_endpoint),
    image: UploadFile = File(...),
    instruction: str = Form(""),
    bg_type: str = Form("white"),
    remove_bg: bool = Form(True),
):
    """
    Photo Enhancement: BG removal → optional img2img → quality score.
    """
    try:
        # Validate everything before the lazy model import (see /generate).
        instruction = _clean_text(instruction, "instruction", allow_empty=True)
        bg_type = _clean_text(bg_type, "bg_type", max_chars=50, allow_empty=False)

        if bg_type not in {"white", "light_gray", "black", "gradient", "warm_gradient"}:
            raise HTTPException(status_code=400, detail=f"Unsupported bg_type: {bg_type}")

        image_bytes = await _read_limited_upload(
            image,
            max_bytes=MAX_IMAGE_BYTES,
            label="image",
            allowed_types=ALLOWED_IMAGE_TYPES,
        )
        img = _load_validated_image(image_bytes, "image")

        m = _get_modules()

        if remove_bg:
            img = m["process_background"](img, bg_type=bg_type)

        if instruction.strip():
            engineered = m["engineer_enhancement_prompt"](instruction, bg_type=bg_type)
            with _acquire_heavy_slot():
                img, scores = m["evaluate_with_retry"](
                    m["edit_image"],
                    engineered,
                    evaluation_prompt=instruction or "professional product photo",
                    init_image=img,
                )
        else:
            engineered = "(background replacement only)"
            scores = m["evaluate_image"](img, instruction or "professional product photo")

        return JSONResponse({
            "engineered_prompt": engineered,
            "image": pil_to_base64(img),
            "quality": scores,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[/enhance] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=_internal_error_detail(e)) from e


@app.post("/batch")
async def batch_process(
    request: Request,
    _: None = Depends(_protect_heavy_endpoint),
    file: UploadFile = File(...),
    style: str = Form("Studio White"),
):
    """
    Batch Studio: Process CSV of products → ZIP of images + scores.

    CSV format: product_name, description, category
    """
    try:
        # Parse and validate the CSV before the lazy model import (see /generate).
        content = await _read_limited_upload(
            file,
            max_bytes=MAX_CSV_BYTES,
            label="CSV",
            allowed_types=ALLOWED_CSV_TYPES,
        )
        df = pd.read_csv(io.BytesIO(content))

        required_cols = {"product_name", "description"}
        if not required_cols.issubset(set(df.columns)):
            raise HTTPException(
                status_code=400,
                detail=f"CSV must have columns: {required_cols}. Got: {list(df.columns)}",
            )

        # Guard: limit CSV rows to prevent OOM
        if len(df) > MAX_CSV_ROWS:
            raise HTTPException(
                status_code=400,
                detail=f"CSV has {len(df)} rows, max allowed is {MAX_CSV_ROWS}.",
            )

        m = _get_modules()

        style_preset = get_style_preset(style)
        images = []
        quality_results = []
        results_data = []
        skipped_rows = 0
        total_description_chars = 0

        for idx, row in df.iterrows():
            # Safe string coercion (handles NaN / non-string values)
            product = str(row.get("product_name", f"product_{idx}")).strip()
            desc = str(row.get("description", "")).strip()
            category = str(row.get("category", "General")).strip()

            if not desc:
                logger.warning(f"[Batch] Skipping row {idx}: empty description")
                skipped_rows += 1
                continue

            total_description_chars += len(desc)
            if total_description_chars > MAX_BATCH_DESCRIPTION_CHARS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Batch descriptions are too large for a single synchronous request. "
                        f"Max cumulative description length is {MAX_BATCH_DESCRIPTION_CHARS} characters."
                    ),
                )

            logger.info(f"[Batch] Processing {idx + 1}/{len(df)}: {product}")

            # Engineer + generate with retry-aware quality gating
            engineered = m["engineer_generation_prompt"](desc, style=style, category=category)
            with _acquire_heavy_slot():
                img, quality = m["evaluate_with_retry"](
                    m["generate_image"],
                    engineered,
                    evaluation_prompt=desc,
                    negative_prompt=style_preset["negative"],
                )

            images.append(img)
            quality_results.append(quality)
            results_data.append({"product": product, "prompt": engineered})

        if not results_data:
            raise HTTPException(status_code=400, detail="No valid batch rows remained after validation.")

        summary = m["compute_batch_summary"](quality_results)
        summary["skipped_rows"] = skipped_rows
        summary["max_rows_allowed"] = MAX_CSV_ROWS

        # Build ZIP
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, (img, rd) in enumerate(zip(images, results_data, strict=True)):
                img_buf = io.BytesIO()
                img.save(img_buf, format="PNG")
                # Safe filename: replace special chars
                safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in rd["product"][:40])
                filename = f"{safe_name}_{i+1}.png"
                zf.writestr(f"images/{filename}", img_buf.getvalue())

            scores_json = json.dumps({
                "results": [
                    {**rd, **qr} for rd, qr in zip(results_data, quality_results, strict=True)
                ],
                "summary": summary,
            }, indent=2, default=str)
            zf.writestr("quality_scores.json", scores_json)

        zip_buffer.seek(0)
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=batch_results.zip"},
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[/batch] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=_internal_error_detail(e)) from e
    finally:
        # Always cleanup VRAM after batch, even on failure. Only touch the model
        # modules if they were actually loaded — a request rejected during CSV
        # validation must not trigger the import it just avoided.
        if _modules is not None:
            try:
                _modules["unload_clip"]()
            except Exception:
                logger.warning("[/batch] CLIP unload failed during cleanup", exc_info=True)
            cleanup_vram()


@app.post("/score")
async def score_image(
    request: Request,
    _: None = Depends(_protect_heavy_endpoint),
    image: UploadFile = File(...),
    prompt: str = Form("product photo"),
):
    """
    Standalone Quality Scoring: Upload image → get all quality metrics.
    """
    try:
        # Validate before the lazy model import (see /generate).
        prompt = _clean_text(prompt, "prompt", allow_empty=False)
        image_bytes = await _read_limited_upload(
            image,
            max_bytes=MAX_IMAGE_BYTES,
            label="image",
            allowed_types=ALLOWED_IMAGE_TYPES,
        )
        img = _load_validated_image(image_bytes, "image")

        m = _get_modules()
        scores = m["evaluate_image"](img, prompt)

        return JSONResponse({"quality": scores})

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[/score] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=_internal_error_detail(e)) from e
