"""
Image Generation — AI Visual Commerce Studio

Stable Diffusion v1.5 with production-grade T4 GPU optimizations:
  - xFormers memory-efficient attention
  - Model CPU offloading (auto VRAM management)
  - Style-aware generation with positive/negative prompts
  - Shared pipeline with SAME optimizations for img2img

Features upgraded from masterclass base:
  - Style preset injection
  - Negative prompt support
  - Config-driven inference parameters
  - img2img shares full optimization path (xFormers + CPU offload)
"""

import configparser
import logging
import os

import torch
from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
from PIL import Image

from src.utils.vram import get_device, get_torch_dtype

logger = logging.getLogger(__name__)

# ── Load config ──
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_config = configparser.ConfigParser()
_config.read(os.path.join(_ROOT_DIR, "config.ini"))

MODEL_NAME = _config.get("Model", "huggingface_model", fallback="runwayml/stable-diffusion-v1-5")
DEFAULT_STEPS = _config.getint("Generation", "inference_steps", fallback=30)
DEFAULT_GUIDANCE = _config.getfloat("Generation", "guidance_scale", fallback=7.5)

# ── Module-level singletons ──
_txt2img_pipe = None
_img2img_pipe = None


def _setup_pipeline_optimizations(pipe):
    """
    Apply T4-optimized memory management to a diffusers pipeline.

    Uses xFormers + CPU offloading instead of manual load/unload.
    """
    device = get_device()

    if device == "cuda":
        # 1. xFormers: memory-efficient attention (saves ~30% VRAM)
        try:
            pipe.enable_xformers_memory_efficient_attention()
            logger.info("[ImageGen] xFormers memory-efficient attention enabled ✓")
        except Exception as e:
            logger.warning(f"[ImageGen] xFormers not available, using attention slicing: {e}")
            pipe.enable_attention_slicing()

        # 2. CPU Offloading: auto-moves components to CPU when idle
        pipe.enable_model_cpu_offload()
        logger.info("[ImageGen] Model CPU offloading enabled ✓")
    else:
        # CPU fallback
        pipe.enable_attention_slicing()
        pipe = pipe.to("cpu")

    return pipe


def get_txt2img_pipeline() -> StableDiffusionPipeline:
    """Get or create the text-to-image pipeline (lazy loaded)."""
    global _txt2img_pipe

    if _txt2img_pipe is None:
        logger.info(f"[ImageGen] Loading SD pipeline: {MODEL_NAME} ...")
        dtype = get_torch_dtype()

        kwargs = {"torch_dtype": dtype}
        if dtype == torch.float16:
            kwargs["variant"] = "fp16"

        _txt2img_pipe = StableDiffusionPipeline.from_pretrained(MODEL_NAME, **kwargs)
        _txt2img_pipe = _setup_pipeline_optimizations(_txt2img_pipe)
        logger.info("[ImageGen] txt2img pipeline ready ✓")

    return _txt2img_pipe


def get_img2img_pipeline() -> StableDiffusionImg2ImgPipeline:
    """
    Get or create the img2img pipeline.

    Shares weights with txt2img AND explicitly applies the same
    xFormers + CPU offload optimizations (fixes audit finding #4).
    """
    global _img2img_pipe

    if _img2img_pipe is None:
        txt2img = get_txt2img_pipeline()
        _img2img_pipe = StableDiffusionImg2ImgPipeline(**txt2img.components)
        # Apply same optimizations — shared components benefit from this
        _img2img_pipe = _setup_pipeline_optimizations(_img2img_pipe)
        logger.info("[ImageGen] img2img pipeline ready (shared weights + same optimizations) ✓")

    return _img2img_pipe


def generate_image(
    prompt: str,
    negative_prompt: str = "",
    num_inference_steps: int | None = None,
    guidance_scale: float | None = None,
    width: int = 512,
    height: int = 512,
) -> Image.Image:
    """
    Generate an image from a text prompt using Stable Diffusion.

    Args:
        prompt: Engineered text prompt (with style tokens).
        negative_prompt: Tokens to avoid in generation.
        num_inference_steps: Denoising steps (default from config).
        guidance_scale: CFG scale (default from config).
        width: Output width (default 512).
        height: Output height (default 512).

    Returns:
        PIL Image.
    """
    pipe = get_txt2img_pipeline()

    steps = num_inference_steps or DEFAULT_STEPS
    guidance = guidance_scale or DEFAULT_GUIDANCE

    logger.info(f"[ImageGen] Generating: steps={steps}, cfg={guidance}, size={width}x{height}")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
    )

    return result.images[0]


def edit_image(
    init_image: Image.Image,
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.7,
    guidance_scale: float | None = None,
) -> Image.Image:
    """
    Edit an image using img2img pipeline.

    Args:
        init_image: Source PIL Image.
        prompt: Engineered edit prompt.
        negative_prompt: Tokens to avoid.
        strength: How much to transform (0=no change, 1=complete).
        guidance_scale: CFG scale.

    Returns:
        PIL Image.
    """
    pipe = get_img2img_pipeline()

    guidance = guidance_scale or DEFAULT_GUIDANCE

    # Ensure input is 512x512 for SD v1.5
    init_image = init_image.convert("RGB").resize((512, 512), Image.LANCZOS)

    logger.info(f"[ImageGen] Editing: strength={strength}, cfg={guidance}")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        image=init_image,
        strength=strength,
        guidance_scale=guidance,
    )

    return result.images[0]
