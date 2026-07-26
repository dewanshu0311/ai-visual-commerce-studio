"""
CLIP-based Relevance Scoring — AI Visual Commerce Studio

Uses OpenAI's CLIP (clip-vit-base-patch32) to measure how well a generated
image matches its text prompt. This is the primary semantic quality metric.

Scoring method: Raw cosine similarity between normalized image and text
embeddings. This avoids the logit_scale saturation issue where sigmoid
over scaled logits (logits_per_image) would saturate near 1.0 and make
the threshold meaningless.

Model: openai/clip-vit-base-patch32 (~0.5GB VRAM)
"""

import logging

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# ── Module-level singletons (lazy loaded) ──
_clip_model = None
_clip_processor = None


def _get_clip():
    """Lazy-load CLIP model and processor to conserve VRAM at startup."""
    global _clip_model, _clip_processor

    if _clip_model is None:
        logger.info(f"[CLIP] Loading {CLIP_MODEL_NAME} ...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
        _clip_model.eval()
        logger.info(f"[CLIP] Loaded on {device.upper()} ✓")

    return _clip_model, _clip_processor


def unload_clip():
    """Explicitly unload CLIP to free VRAM (use in batch cleanup)."""
    global _clip_model, _clip_processor
    _clip_model = None
    _clip_processor = None
    from src.utils.vram import cleanup_vram
    cleanup_vram()
    logger.info("[CLIP] Unloaded ✓")


def compute_clip_score(image: Image.Image, text_prompt: str) -> float:
    """
    Compute CLIP cosine similarity between an image and a text prompt.

    Uses raw cosine similarity (not sigmoid over logits) to avoid saturation.
    CLIP's logits_per_image = cosine_similarity * logit_scale (~100), which
    makes sigmoid(logits) saturate near 1.0 for any reasonable match.
    Instead, we compute the raw cosine similarity directly in [0, 1] range.

    Args:
        image: PIL Image to evaluate.
        text_prompt: The text description the image should match.

    Returns:
        float: Cosine similarity in [0, 1] range.
               Typical scores: 0.18–0.25 (weak match), 0.25–0.35 (good), > 0.35 (excellent).
    """
    model, processor = _get_clip()
    device = next(model.parameters()).device

    inputs = processor(
        text=[text_prompt],
        images=image,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        # Get separate embeddings instead of using logits_per_image
        image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
        text_features = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        # L2 normalize → cosine similarity
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

        # Raw cosine similarity (no logit_scale multiplication)
        cosine_sim = (image_features @ text_features.T)[0, 0].item()

    # Clamp to [0, 1] — cosine similarity can be negative for very poor matches
    score = max(0.0, cosine_sim)
    return round(score, 4)
