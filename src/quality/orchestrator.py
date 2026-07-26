"""
Quality Pipeline Orchestrator — AI Visual Commerce Studio

Runs the full multi-metric quality evaluation on a generated image:
  1. CLIP relevance score (text ↔ image alignment)
  2. Sharpness (Laplacian variance)
  3. Aesthetic / visual quality (PIL composite)
  4. Pass/Fail decision based on configurable thresholds
  5. Auto-regeneration support (up to MAX_RETRIES attempts)

Returns a structured dict that feeds the Quality Dashboard tab.
"""

import configparser
import logging
import os

from PIL import Image

from src.quality.aesthetic import compute_visual_quality_score
from src.quality.clip_scoring import compute_clip_score
from src.quality.sharpness import compute_sharpness

logger = logging.getLogger(__name__)

# ── Load thresholds from config.ini ──
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_config = configparser.ConfigParser()
_config.read(os.path.join(_ROOT_DIR, "config.ini"))

CLIP_THRESHOLD = _config.getfloat("Quality", "clip_threshold", fallback=0.25)
SHARPNESS_THRESHOLD = _config.getfloat("Quality", "sharpness_threshold", fallback=100.0)
AESTHETIC_THRESHOLD = _config.getfloat("Quality", "aesthetic_threshold", fallback=5.0)
AUTO_REGENERATE = _config.getboolean("Quality", "auto_regenerate", fallback=False)
MAX_RETRIES = 3


def evaluate_image(image: Image.Image, prompt: str) -> dict:
    """
    Run the full quality pipeline on a single image.

    Args:
        image: PIL Image to evaluate.
        prompt: The text prompt used to generate this image.

    Returns:
        dict with keys:
            - clip_score (float): CLIP cosine similarity [0, 1]
            - sharpness (float): Laplacian variance
            - aesthetic (float): Visual quality [0, 10]
            - passed (bool): True if all metrics exceed thresholds
            - details (dict): Per-metric pass/fail breakdown
    """
    clip_score = compute_clip_score(image, prompt)
    sharpness = compute_sharpness(image)
    aesthetic = compute_visual_quality_score(image)

    clip_pass = clip_score >= CLIP_THRESHOLD
    sharp_pass = sharpness >= SHARPNESS_THRESHOLD
    aesthetic_pass = aesthetic >= AESTHETIC_THRESHOLD
    overall = clip_pass and sharp_pass and aesthetic_pass

    result = {
        "clip_score": clip_score,
        "sharpness": sharpness,
        "aesthetic": aesthetic,
        "passed": overall,
        "details": {
            "clip_pass": clip_pass,
            "sharpness_pass": sharp_pass,
            "aesthetic_pass": aesthetic_pass,
        },
    }

    status = "✅ PASS" if overall else "❌ FAIL"
    logger.info(
        f"[Quality] {status} | CLIP={clip_score:.3f} | "
        f"Sharp={sharpness:.1f} | Aesthetic={aesthetic:.1f}"
    )

    return result


def _result_rank(result: dict) -> tuple:
    """Rank results so passed images win, then higher metric values."""
    return (
        int(result.get("passed", False)),
        float(result.get("clip_score", 0.0)),
        float(result.get("aesthetic", 0.0)),
        float(result.get("sharpness", 0.0)),
    )


def evaluate_with_retry(
    generate_fn,
    prompt: str,
    evaluation_prompt: str | None = None,
    **gen_kwargs,
) -> tuple:
    """
    Generate an image and evaluate quality, retrying on failure.

    Implements the auto_regenerate feature documented in config.ini.
    If all retries fail, returns the best result by overall metric rank.

    Args:
        generate_fn: Callable that generates an image (e.g., generate_image).
        prompt: Text prompt used for generation.
        evaluation_prompt: Prompt used for quality evaluation. If None,
                           the generation prompt is reused.
        **gen_kwargs: Additional kwargs passed to generate_fn.

    Returns:
        tuple: (best_image, best_quality_result)
    """
    best_image = None
    best_result = None
    best_rank = (-1, -1.0, -1.0, -1.0)
    quality_prompt = evaluation_prompt or prompt

    max_attempts = MAX_RETRIES if AUTO_REGENERATE else 1

    for attempt in range(max_attempts):
        image = generate_fn(prompt=prompt, **gen_kwargs)
        result = evaluate_image(image, quality_prompt)
        result["attempts_used"] = attempt + 1
        result["max_attempts"] = max_attempts

        rank = _result_rank(result)
        if rank > best_rank:
            best_rank = rank
            best_image = image
            best_result = result

        if result["passed"]:
            if attempt > 0:
                logger.info(f"[Quality] Passed on attempt {attempt + 1}/{max_attempts}")
            return best_image, best_result

        if attempt < max_attempts - 1:
            logger.info(
                f"[Quality] Failed attempt {attempt + 1}/{max_attempts}, retrying..."
            )

    logger.warning(
        f"[Quality] All {max_attempts} attempts failed. "
        f"Returning best result (CLIP={best_result['clip_score']:.3f}, "
        f"Aesthetic={best_result['aesthetic']:.1f}, Sharpness={best_result['sharpness']:.1f})."
    )
    return best_image, best_result


def evaluate_batch(images: list, prompts: list) -> list:
    """
    Evaluate a batch of images and return aggregate results.

    Args:
        images: List of PIL Images.
        prompts: Corresponding list of text prompts.

    Returns:
        List of result dicts (same format as evaluate_image).
    """
    results = []
    for i, (img, prompt) in enumerate(zip(images, prompts, strict=True)):
        logger.info(f"[Quality] Evaluating image {i + 1}/{len(images)} ...")
        result = evaluate_image(img, prompt)
        results.append(result)
    return results


def compute_batch_summary(results: list) -> dict:
    """
    Compute aggregate statistics from a batch evaluation.

    Returns:
        dict with keys: avg_clip, avg_sharpness, avg_aesthetic,
                        pass_rate, total, passed_count, failed_count
    """
    total = len(results)
    if total == 0:
        return {"total": 0, "pass_rate": 0.0}

    passed_count = sum(1 for r in results if r["passed"])
    avg_clip = sum(r["clip_score"] for r in results) / total
    avg_sharpness = sum(r["sharpness"] for r in results) / total
    avg_aesthetic = sum(r["aesthetic"] for r in results) / total

    return {
        "total": total,
        "passed_count": passed_count,
        "failed_count": total - passed_count,
        "pass_rate": round(passed_count / total * 100, 1),
        "avg_clip": round(avg_clip, 4),
        "avg_sharpness": round(avg_sharpness, 1),
        "avg_aesthetic": round(avg_aesthetic, 1),
    }
