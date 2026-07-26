"""
LLM Backend: llama-cpp-python (GGUF models) — LEGACY

This module only activates when config.ini has `backend = llama`.
It is NOT imported by default. The primary backend is Qwen (transformers).

Loads a GGUF model for fast CPU inference.
Auto-downloads from HuggingFace if the file is not found locally.
"""

import configparser
import logging
import os

logger = logging.getLogger(__name__)

# ── Load configuration ──
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_config = configparser.ConfigParser()
_config.read(os.path.join(_ROOT_DIR, "config.ini"))

_model_dir = os.path.join(_ROOT_DIR, _config.get("LLM", "gguf_model_dir"))
_gguf_filename = _config.get("LLM", "gguf_model_filename")
_gguf_hf_repo = _config.get("LLM", "gguf_hf_repo")
_gguf_hf_filename = _config.get("LLM", "gguf_hf_filename")
_n_ctx = _config.getint("LLM", "n_ctx")
_n_batch = _config.getint("LLM", "n_batch")
_n_threads = _config.getint("LLM", "n_threads")

# ── Lazy-loaded singleton ──
_llm = None


def _get_llm():
    """Lazy-load the GGUF model on first use. Downloads if missing."""
    global _llm
    if _llm is not None:
        return _llm

    from llama_cpp import Llama

    os.makedirs(_model_dir, exist_ok=True)
    model_path = os.path.join(_model_dir, _gguf_filename)

    if not os.path.isfile(model_path):
        logger.info(f"[LLM-GGUF] Model not found. Downloading from {_gguf_hf_repo} ...")
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(
            repo_id=_gguf_hf_repo,
            filename=_gguf_hf_filename,
            local_dir=_model_dir,
            local_dir_use_symlinks=False,
        )
        logger.info(f"[LLM-GGUF] Downloaded → {model_path}")

    thread_count = _n_threads if _n_threads > 0 else (os.cpu_count() or 4)

    logger.info(f"[LLM-GGUF] Loading: {os.path.basename(model_path)}")
    _llm = Llama(
        model_path=model_path,
        n_ctx=_n_ctx,
        n_batch=_n_batch,
        n_gpu_layers=0,
        n_threads=thread_count,
        verbose=False,
    )
    logger.info("[LLM-GGUF] Model loaded ✓")
    return _llm


# ── Prompt templates (Qwen chat format) ──
GENERATION_TEMPLATE = (
    "<|im_start|>system\n"
    "You are an expert prompt engineer for AI image generation. "
    "Rewrite the following user prompt to be more detailed, vivid, and creative — "
    "specify style, lighting, composition, and relevant visual details. "
    "Output only the improved prompt, nothing else."
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "{user_prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

EDITING_TEMPLATE = (
    "<|im_start|>system\n"
    "You are an expert prompt engineer for AI image editing. "
    "Rewrite the following user prompt to be clear and specific about what changes to make "
    "to the existing image. Output only the improved prompt, nothing else."
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "{user_prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def engineer_generation_prompt(user_prompt, max_tokens=256, temperature=0.7):
    """Engineer a detailed prompt for image generation using GGUF model."""
    llm = _get_llm()
    prompt = GENERATION_TEMPLATE.format(user_prompt=user_prompt)
    response = llm(prompt, max_tokens=max_tokens, temperature=temperature, stop=["<|im_end|>"])
    return response["choices"][0]["text"].strip()


def engineer_editing_prompt(user_prompt, max_tokens=256, temperature=0.7):
    """Engineer a specific prompt for image editing using GGUF model."""
    llm = _get_llm()
    prompt = EDITING_TEMPLATE.format(user_prompt=user_prompt)
    response = llm(prompt, max_tokens=max_tokens, temperature=temperature, stop=["<|im_end|>"])
    return response["choices"][0]["text"].strip()
