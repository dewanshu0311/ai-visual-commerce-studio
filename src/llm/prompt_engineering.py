"""
Prompt Engineering — AI Visual Commerce Studio

Upgraded from masterclass base to support:
  - Style-aware prompt engineering (injects style presets)
  - Product category context
  - Photo enhancement prompts (for img2img editing)
  - Backward compatibility with original API
  - LAZY LOADING: Qwen is only loaded on first actual prompt call,
    not at import time, so /health and lightweight endpoints stay fast.

Backends: Qwen 2.5-0.5B-Instruct (HuggingFace transformers) or GGUF (llama-cpp)
"""

import os
import logging
import configparser

logger = logging.getLogger(__name__)

# ── Load config ──
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_config = configparser.ConfigParser()
_config.read(os.path.join(_ROOT_DIR, "config.ini"))
_backend = _config.get("LLM", "backend", fallback="qwen").strip().lower()

logger.info(f"[PromptEng] Backend configured: {_backend}")

# ── Import style system ──
from src.image_gen.styles import get_style_preset, get_category_hint

# ── Lazy-loaded Qwen singletons ──
_qwen_model = None
_qwen_tokenizer = None
_qwen_loaded = False


def _load_qwen():
    """Lazy-load Qwen model and tokenizer on first use (not at import)."""
    global _qwen_model, _qwen_tokenizer, _qwen_loaded

    if _qwen_loaded:
        return _qwen_model, _qwen_tokenizer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = _config.get("LLM", "qwen_model_name", fallback="Qwen/Qwen2.5-0.5B-Instruct")

    logger.info(f"[PromptEng] Loading {model_name} (lazy) ...")
    _qwen_tokenizer = AutoTokenizer.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    _qwen_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        _qwen_model = _qwen_model.to("cpu")

    _qwen_loaded = True
    logger.info(f"[PromptEng] Qwen loaded on {device.upper()} ({dtype}) ✓")
    return _qwen_model, _qwen_tokenizer


# ═══════════════════════════════════════════════════════════════════
# Internal generation functions
# ═══════════════════════════════════════════════════════════════════

def _engineer_raw(user_prompt, system_message, max_new_tokens=256, temperature=0.7):
    """Core generation — dispatches to the configured backend."""
    if _backend == "qwen":
        return _qwen_generate(user_prompt, system_message, max_new_tokens, temperature)
    elif _backend == "llama":
        return _gguf_generate(user_prompt, max_new_tokens, temperature)
    else:
        raise ValueError(f"Unknown LLM backend '{_backend}'. Use 'qwen' or 'llama'.")


def _qwen_generate(user_prompt, system_message, max_new_tokens=256, temperature=0.7):
    """Generate via Qwen (HuggingFace transformers)."""
    import torch

    model, tokenizer = _load_qwen()

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated_tokens = output[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def _gguf_generate(user_prompt, max_new_tokens=256, temperature=0.7):
    """Generate via GGUF (llama-cpp-python) — legacy fallback."""
    from src.llm.llm import engineer_generation_prompt as gguf_gen
    return gguf_gen(user_prompt, max_new_tokens, temperature)


# ═══════════════════════════════════════════════════════════════════
# PUBLIC API — Style-Aware Prompt Engineering
# ═══════════════════════════════════════════════════════════════════

def engineer_generation_prompt(
    user_prompt: str,
    style: str = "Studio White",
    category: str = "General",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """
    Engineer a detailed, style-aware prompt for product image generation.

    Args:
        user_prompt: User's raw product description.
        style: Photography style (e.g., 'Studio White', 'Lifestyle').
        category: Product category (e.g., 'Electronics', 'Fashion').

    Returns:
        str: Engineered prompt ready for Stable Diffusion.
    """
    style_preset = get_style_preset(style)
    category_hint = get_category_hint(category)

    system_message = (
        "You are an expert prompt engineer for AI product photography. "
        f"The target photography style is: {style}. "
        f"Style description: {style_preset['positive']}. "
        f"Product category context: {category_hint}. "
        "Rewrite the user's product description into a detailed, vivid image generation prompt. "
        "Include specific details about lighting, composition, background, texture, and mood. "
        "The prompt should be optimized for Stable Diffusion image generation. "
        "Output ONLY the improved prompt, nothing else."
    )

    engineered = _engineer_raw(user_prompt, system_message, max_new_tokens, temperature)

    # Append style tokens if not already present
    if style_preset["positive"] not in engineered:
        engineered = f"{engineered}, {style_preset['positive']}"

    return engineered


def engineer_editing_prompt(
    user_prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """
    Engineer a prompt for image editing (img2img).

    Args:
        user_prompt: User's raw editing instruction.

    Returns:
        str: Engineered edit prompt.
    """
    system_message = (
        "You are an expert prompt engineer for AI image editing. "
        "Rewrite the following user instruction to be clear and specific about what changes "
        "to make to the existing image. Focus on the specific edits needed: style changes, "
        "object modifications, color adjustments, background changes, etc. "
        "Keep it concise and actionable. Output ONLY the improved prompt."
    )

    return _engineer_raw(user_prompt, system_message, max_new_tokens, temperature)


def engineer_enhancement_prompt(
    user_prompt: str,
    bg_type: str = "white",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """
    Engineer a prompt for photo enhancement / background replacement.

    Args:
        user_prompt: User's description of desired enhancement.
        bg_type: Target background type.

    Returns:
        str: Engineered enhancement prompt.
    """
    system_message = (
        "You are an expert prompt engineer for product photo enhancement. "
        f"The product will be placed on a {bg_type} background. "
        "Rewrite the user's instruction to describe the ideal final image: "
        "professional lighting, clean composition, and product-focused framing. "
        "Output ONLY the improved prompt."
    )

    return _engineer_raw(user_prompt, system_message, max_new_tokens, temperature)


# ── Backward compatibility ──
def engineer_prompt(user_prompt, max_new_tokens=256, temperature=0.7):
    """Legacy alias — use engineer_generation_prompt instead."""
    return engineer_generation_prompt(user_prompt, max_new_tokens=max_new_tokens, temperature=temperature)
