"""
Sharpness Measurement — AI Visual Commerce Studio

Measures image sharpness using the variance of the Laplacian operator.
Uses a center-crop (not resize) to preserve native pixel gradients.

Higher variance = sharper image.
Typical range: 50–200 for good images, < 50 is blurry.
"""

import cv2
import numpy as np
from PIL import Image


def compute_sharpness(image: Image.Image) -> float:
    """
    Compute sharpness using Laplacian variance on a center crop.

    We center-crop instead of resizing to avoid introducing interpolation
    artifacts that corrupt the gradient variance measurement.

    Args:
        image: PIL Image to evaluate.

    Returns:
        float: Laplacian variance. Higher = sharper.
    """
    gray = image.convert("L")

    # Center-crop 256×256 to avoid resize artifacts
    w, h = gray.size
    crop_size = min(256, w, h)
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    gray_crop = gray.crop((left, top, left + crop_size, top + crop_size))

    img_array = np.array(gray_crop, dtype=np.float64)

    # Laplacian kernel measures 2nd-order derivatives (edges)
    laplacian = cv2.Laplacian(img_array, cv2.CV_64F)
    variance = float(laplacian.var())

    return round(variance, 1)
