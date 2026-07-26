"""Shared pytest fixtures.

Tests here deliberately avoid torch/diffusers so the suite runs on CPU-only CI
in seconds. Heavy model code is exercised separately via `src.utils.smoke_test`.
"""

import pathlib
import sys

import pytest
from PIL import Image, ImageDraw, ImageFilter

# Make the repo root importable (`import main`, `import src...`)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


@pytest.fixture
def sharp_image() -> Image.Image:
    """A high-frequency checkerboard — should score high on Laplacian variance."""
    img = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(img)
    for y in range(0, 512, 16):
        for x in range(0, 512, 16):
            if (x // 16 + y // 16) % 2 == 0:
                draw.rectangle([x, y, x + 15, y + 15], fill="black")
    return img


@pytest.fixture
def blurry_image(sharp_image: Image.Image) -> Image.Image:
    """The same checkerboard, heavily blurred — should score far lower."""
    return sharp_image.filter(ImageFilter.GaussianBlur(radius=8))


@pytest.fixture
def mid_gray_image() -> Image.Image:
    """Flat mid-gray: near-zero contrast, zero saturation."""
    return Image.new("RGB", (256, 256), (135, 135, 135))
