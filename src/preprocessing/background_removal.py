"""
Background Removal & Compositing — AI Visual Commerce Studio

Uses U2-Net (via the `rembg` package) for automatic product isolation.
Supports compositing onto solid/gradient backgrounds.
"""

import logging
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def remove_background(image: Image.Image) -> Image.Image:
    """
    Remove background using U2-Net (via rembg).

    Args:
        image: Input PIL Image (any mode).

    Returns:
        PIL Image in RGBA mode with transparent background.
    """
    from rembg import remove

    logger.info("[BG] Running U2-Net background removal ...")
    output = remove(image)
    logger.info("[BG] Background removed ✓")
    return output


def composite_on_solid(product: Image.Image, bg_color=(255, 255, 255)) -> Image.Image:
    """
    Composite an RGBA product image onto a solid color background.

    Args:
        product: PIL Image with transparent background (RGBA).
        bg_color: Tuple (R, G, B) for the background color.

    Returns:
        PIL Image in RGB mode.
    """
    if product.mode != "RGBA":
        product = product.convert("RGBA")

    background = Image.new("RGBA", product.size, bg_color + (255,))
    background.paste(product, (0, 0), product)
    return background.convert("RGB")


def composite_on_gradient(
    product: Image.Image,
    color_top=(240, 240, 245),
    color_bottom=(200, 200, 210),
) -> Image.Image:
    """
    Composite product onto a vertical linear gradient background.

    Args:
        product: PIL Image with transparent background (RGBA).
        color_top: RGB tuple for gradient start (top).
        color_bottom: RGB tuple for gradient end (bottom).

    Returns:
        PIL Image in RGB mode.
    """
    if product.mode != "RGBA":
        product = product.convert("RGBA")

    w, h = product.size
    gradient = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(gradient)

    for y in range(h):
        ratio = y / max(h - 1, 1)
        r = int(color_top[0] + (color_bottom[0] - color_top[0]) * ratio)
        g = int(color_top[1] + (color_bottom[1] - color_top[1]) * ratio)
        b = int(color_top[2] + (color_bottom[2] - color_top[2]) * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    gradient = gradient.convert("RGBA")
    gradient.paste(product, (0, 0), product)
    return gradient.convert("RGB")


# ── Background type dispatcher ──
BACKGROUND_TYPES = {
    "white": lambda img: composite_on_solid(img, (255, 255, 255)),
    "light_gray": lambda img: composite_on_solid(img, (245, 245, 245)),
    "black": lambda img: composite_on_solid(img, (20, 20, 20)),
    "gradient": lambda img: composite_on_gradient(img),
    "warm_gradient": lambda img: composite_on_gradient(img, (255, 245, 235), (255, 220, 200)),
}


def process_background(image: Image.Image, bg_type: str = "white") -> Image.Image:
    """
    Full pipeline: remove background → composite onto chosen background.

    Args:
        image: Input product photo (RGB).
        bg_type: One of 'white', 'light_gray', 'black', 'gradient', 'warm_gradient'.

    Returns:
        PIL Image with clean background (RGB).
    """
    # Step 1: Remove background
    isolated = remove_background(image)

    # Step 2: Composite onto selected background
    compositor = BACKGROUND_TYPES.get(bg_type, BACKGROUND_TYPES["white"])
    result = compositor(isolated)

    return result
