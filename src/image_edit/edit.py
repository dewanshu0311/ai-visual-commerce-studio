"""
Image Editing — Stable Diffusion Img2Img (Legacy Compatibility Layer)

This module is maintained for backward compatibility with the masterclass.
New code should use src.image_gen.generate.edit_image() directly.

Delegates to the unified pipeline in generate.py which includes
xFormers + CPU offloading optimizations.
"""

from PIL import Image
from src.image_gen.generate import edit_image as _unified_edit


def edit_image(init_image: Image.Image, prompt: str, strength=0.7, guidance_scale=8):
    """
    Edit an image using Stable Diffusion Img2Img.

    Delegates to the unified pipeline in generate.py for proper
    VRAM management (xFormers + CPU offload).

    Returns a PIL Image.
    """
    return _unified_edit(
        init_image=init_image,
        prompt=prompt,
        strength=strength,
        guidance_scale=guidance_scale,
    )
