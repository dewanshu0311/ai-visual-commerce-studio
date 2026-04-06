"""
VRAM Management Utilities — AI Visual Commerce Studio

Production-grade GPU memory management for Google Colab T4 (16GB VRAM).
Uses diffusers native offloading + xformers instead of manual load/unload.
"""

import gc
import logging

logger = logging.getLogger(__name__)


def cleanup_vram():
    """
    Force GPU memory cleanup after heavy operations.

    Calls torch.cuda.empty_cache() and gc.collect() to return
    fragmented VRAM back to the allocator. Use after batch runs
    or when switching between large model pipelines.
    """
    try:
        import torch
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated() / 1024**2
            torch.cuda.empty_cache()
            gc.collect()
            after = torch.cuda.memory_allocated() / 1024**2
            logger.info(f"[VRAM] Cleanup: {before:.0f}MB → {after:.0f}MB (freed {before - after:.0f}MB)")
        else:
            gc.collect()
    except ImportError:
        gc.collect()


def get_device():
    """Return 'cuda' if a GPU is available, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_torch_dtype():
    """Return float16 for CUDA, float32 for CPU."""
    import torch
    return torch.float16 if get_device() == "cuda" else torch.float32


def log_vram_usage(tag: str = ""):
    """Log current VRAM usage (for debugging / notebook cells)."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            total = torch.cuda.get_device_properties(0).total_mem / 1024**2
            logger.info(
                f"[VRAM {tag}] Allocated: {allocated:.0f}MB | "
                f"Reserved: {reserved:.0f}MB | Total: {total:.0f}MB"
            )
    except ImportError:
        pass
