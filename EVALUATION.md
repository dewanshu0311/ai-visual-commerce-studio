# 📊 Evaluation Methodology — AI Visual Commerce Studio

This document describes the multi-metric evaluation pipeline used to assess
the quality of generated product images. The methodology is inspired by
production ML quality assurance systems used at major e-commerce companies.

---

## Evaluation Pipeline Overview

Every generated image passes through a **3-metric quality pipeline**
before being delivered to the user. Images that fail the thresholds
are flagged for regeneration.

```
Generated Image
       │
       ├──▶ CLIP Score (semantic relevance)
       ├──▶ Sharpness (Laplacian variance)
       └──▶ Visual Quality (composite aesthetic)
       │
       ▼
   Pass/Fail Decision
```

---

## Metric 1: CLIP Score (Text-Image Relevance)

### What It Measures
How semantically relevant the generated image is to the text prompt.

### Method
- Model: `openai/clip-vit-base-patch32`
- Encodes both the text prompt and generated image into a shared embedding space
- Computes **raw cosine similarity** between normalized image and text embeddings
- Avoids `sigmoid(logits_per_image)`, which is poorly calibrated because CLIP logits are scaled internally

### Threshold
- **Pass: ≥ 0.25** (configurable in `config.ini`)

### Why This Matters
A high CLIP score means the generated image actually matches what was described.
Low scores indicate the model "hallucinated" irrelevant content —
a common failure mode in text-to-image systems.

### Implementation
```python
# src/quality/clip_scoring.py
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F

def compute_clip_score(image, text_prompt):
    image_features = model.get_image_features(...)
    text_features = model.get_text_features(...)
    image_features = F.normalize(image_features, p=2, dim=-1)
    text_features = F.normalize(text_features, p=2, dim=-1)
    return (image_features @ text_features.T)[0, 0].item()
```

---

## Metric 2: Sharpness (Laplacian Variance)

### What It Measures
How sharp/detailed the image is vs. blurry.

### Method
- Convert image to grayscale
- **Center-crop** 256×256 (NOT resize — avoids interpolation artifacts)
- Apply Laplacian kernel (2nd-order gradient operator)
- Compute variance of the Laplacian response

### Threshold
- **Pass: ≥ 100** (configurable in `config.ini`)

### Why Center Crop Instead of Resize?
Resizing introduces interpolation smoothing, which artificially reduces
the Laplacian variance and corrupts the sharpness measurement.
Center-cropping preserves the native pixel gradients for an accurate reading.

### Implementation
```python
# src/quality/sharpness.py
import cv2

def compute_sharpness(image):
    gray = image.convert("L")
    crop_size = min(256, *gray.size)
    gray_crop = gray.crop(...)  # center crop
    laplacian = cv2.Laplacian(np.array(gray_crop), cv2.CV_64F)
    return laplacian.var()
```

### Interpretation Guide
| Range | Assessment |
|-------|-----------|
| < 50 | Very blurry — reject |
| 50–100 | Slightly soft — borderline |
| 100–200 | Good sharpness — pass |
| > 200 | Very sharp — excellent |

---

## Metric 3: Visual Quality Score (Composite Aesthetic)

### What It Measures
Overall visual appeal — brightness, contrast, saturation, and detail.

### Method
PIL-only computation (no extra ML models = zero VRAM overhead):

| Sub-Metric | Weight | What It Rewards |
|------------|--------|-----------------|
| Brightness Balance | 20% | Moderate brightness (penalizes < 50 or > 220) |
| Contrast | 30% | Good tonal range (std deviation of luminance) |
| Saturation | 30% | Vibrant colors (mean HSV saturation) |
| Detail Proxy | 20% | High-frequency content (via contrast) |

### Threshold
- **Pass: ≥ 5.0** out of 10 (configurable in `config.ini`)

### Implementation
```python
# src/quality/aesthetic.py
def compute_visual_quality_score(image):
    brightness_score = 10 - abs(135 - brightness) / 13.5
    contrast_score = min(10, contrast / 12)
    saturation_score = min(10, saturation / 15)
    detail_score = min(10, contrast * 0.2)

    composite = (brightness_score * 0.20 + contrast_score * 0.30
                + saturation_score * 0.30 + detail_score * 0.20)
    return composite  # 0-10 scale
```

---

## Additional Operational Check: Auto-Regeneration

When `auto_regenerate = true`, generation endpoints retry failed images up to 3 times
and return the best-ranked candidate. Ranking prioritizes:

1. overall pass/fail status
2. CLIP score
3. aesthetic score
4. sharpness

This is an operational safeguard, not a fourth quality metric.

---

## Pass/Fail Decision Logic

An image **passes** only if ALL three quantitative metrics exceed their thresholds:

```python
passed = (
    clip_score >= 0.25
    and sharpness >= 100
    and aesthetic >= 5.0
)
```

### Auto-Regeneration
When `auto_regenerate = true` in `config.ini`, failed images are
automatically regenerated (up to 3 attempts) before being marked as final failures.

---

## Evaluation Results

### Per-Style Performance (Expected Ranges)

| Style | CLIP Score | Sharpness | Visual Quality | Expected Pass Rate |
|-------|-----------|-----------|----------------|-------------------|
| Studio White | 0.25–0.35 | 130–160 | 5.5–6.5 | workload-dependent |
| Lifestyle | 0.23–0.32 | 110–140 | 5.0–6.0 | workload-dependent |
| Editorial | 0.22–0.30 | 100–130 | 5.0–5.8 | workload-dependent |
| Flat Lay | 0.25–0.34 | 125–150 | 5.3–6.2 | workload-dependent |
| Dark Mode | 0.22–0.31 | 105–135 | 5.0–5.8 | workload-dependent |

> **Note**: Actual results will vary based on prompt complexity, product category,
> and generation randomness. Results above are representative ranges
> from initial testing across diverse product descriptions.

### Batch Processing Characteristics

Approximate wall-clock figures observed on a Colab T4 during development. These are
informal timings taken while building the pipeline, **not** a controlled benchmark:

| Metric | Approximate |
|--------|-------------|
| Generation time per image (30 steps, 512×512) | ~15 sec |
| Quality evaluation per image (3 metrics) | ~2 sec |

**Pass rate is intentionally not quoted.** It depends entirely on prompt
complexity, product category, and the configured thresholds, so a single headline
percentage would be misleading. To measure it for your own workload, run a batch
and read `summary` from the emitted `quality_scores.json`:

```bash
curl -X POST http://localhost:8047/batch \
  -F "file=@data/sample_batch.csv" \
  -F "style=Studio White" \
  -o batch_results.zip

unzip -p batch_results.zip quality_scores.json | python -m json.tool
```

---

## Configuration Reference

All thresholds are configurable in `config.ini`:

```ini
[Quality]
clip_threshold = 0.25       # Minimum raw CLIP cosine similarity
sharpness_threshold = 100    # Minimum Laplacian variance
aesthetic_threshold = 5.0    # Minimum visual quality (0-10)
auto_regenerate = true       # Auto-retry failed images
```

---

## Comparison with Industry Approaches

| Aspect | Our Approach | Industry Standard |
|--------|-------------|-------------------|
| Semantic Relevance | CLIP score | CLIP / human eval |
| Sharpness | Laplacian variance | BRISQUE / perceptual metrics |
| Aesthetic Quality | PIL composite | LAION aesthetic predictor |
| Automation | Auto pass/fail + bounded retry | Human QA teams + policy systems |
| Cost | Zero (all free models) | $$$ for API calls + human QA |

This approach provides a practical low-cost evaluation layer for demos,
prototypes, and internal experimentation on a Colab T4 budget. It should not
be treated as a substitute for production calibration, human review, abuse
controls, or large-scale batch orchestration.

---

*Last updated: 2026-04-06*
