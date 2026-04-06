"""
Visual Quality (Aesthetic) Scoring — AI Visual Commerce Studio

PIL-only composite score that measures visual quality without requiring
any additional ML models (no VRAM overhead).

Metrics combined:
  - Brightness balance   (20%) — penalizes too dark or too bright
  - Contrast             (30%) — rewards good tonal range
  - Saturation           (30%) — rewards vibrant colors
  - Detail proxy         (20%) — high-frequency content via contrast

Score range: 0–10 (higher is better). Target: > 5.0
"""

import numpy as np
from PIL import Image


def compute_brightness(image: Image.Image) -> float:
    """Compute mean brightness (0–255)."""
    gray = np.array(image.convert("L"), dtype=np.float64)
    return float(gray.mean())


def compute_contrast(image: Image.Image) -> float:
    """Compute RMS contrast as standard deviation of luminance."""
    gray = np.array(image.convert("L"), dtype=np.float64)
    return float(gray.std())


def compute_saturation(image: Image.Image) -> float:
    """Compute mean saturation (0–255) from HSV color space."""
    hsv = np.array(image.convert("HSV"), dtype=np.float64)
    return float(hsv[:, :, 1].mean())


def compute_colorfulness(image: Image.Image) -> float:
    """
    Compute image colorfulness using the Hasler & Süsstrunk (2003) metric.
    More robust than raw saturation for measuring color diversity.
    """
    img = np.array(image.convert("RGB"), dtype=np.float64)
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)

    rg_mean, rg_std = rg.mean(), rg.std()
    yb_mean, yb_std = yb.mean(), yb.std()

    std_root = np.sqrt(rg_std**2 + yb_std**2)
    mean_root = np.sqrt(rg_mean**2 + yb_mean**2)

    return float(std_root + 0.3 * mean_root)


def compute_visual_quality_score(image: Image.Image) -> float:
    """
    Compute composite visual quality score (0–10 scale).

    Combines:
      - Brightness balance (20%): penalizes < 50 or > 220
      - Contrast (30%): rewards range 40–120
      - Saturation (30%): rewards range 30–150
      - Detail proxy (20%): high-frequency via contrast

    Returns:
        float: Quality score in [0, 10]. Target: > 5.0
    """
    brightness = compute_brightness(image)
    contrast = compute_contrast(image)
    saturation = compute_saturation(image)

    # ── Brightness: bell curve centered at 135, penalize extremes ──
    brightness_score = 10.0 - abs(135.0 - brightness) / 13.5
    brightness_score = max(0.0, min(10.0, brightness_score))

    # ── Contrast: linear up to 10 (saturates at contrast=120) ──
    contrast_score = min(10.0, contrast / 12.0)

    # ── Saturation: linear up to 10 (saturates at saturation=150) ──
    saturation_score = min(10.0, saturation / 15.0)

    # ── Detail proxy: uses contrast as approximation ──
    detail_score = min(10.0, contrast * 0.2)

    # ── Weighted composite ──
    composite = (
        brightness_score * 0.20
        + contrast_score * 0.30
        + saturation_score * 0.30
        + detail_score * 0.20
    )

    return round(composite, 1)


# Backward-compatible alias
compute_aesthetic_score = compute_visual_quality_score
