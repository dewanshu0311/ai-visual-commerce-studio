<div align="center">

# 🎨 AI Visual Commerce Studio

### Multi-Modal Product Asset Generator

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Stable Diffusion](https://img.shields.io/badge/SD-v1.5-purple.svg)](https://huggingface.co/runwayml/stable-diffusion-v1-5)
[![Qwen 2.5](https://img.shields.io/badge/Qwen-2.5--0.5B-green.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![CLIP](https://img.shields.io/badge/CLIP-ViT--B32-orange.svg)](https://huggingface.co/openai/clip-vit-base-patch32)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**An end-to-end AI system that transforms raw product photos and text descriptions into professional e-commerce imagery with automated quality scoring, brand consistency enforcement, and batch processing.**

[Features](#-features) · [Quick Start](#-quick-start) · [Architecture](#-system-architecture) · [Evaluation](#-evaluation) · [Tech Stack](#-tech-stack)

</div>

---

## 🔥 The Problem

E-commerce companies spend **millions annually** on product photography studios, professional photographers, and post-production teams. Every product listing needs clean white backgrounds, lifestyle imagery, multiple style variations, and consistent brand identity — all at massive scale.

**AI Visual Commerce Studio** solves this by providing an automated, AI-powered pipeline that generates studio-quality product images from simple text descriptions or raw photos, with built-in quality assurance.

### Who Needs This?

| Industry | Use Case |
|----------|----------|
| **Flipkart, Amazon, Myntra** | Thousands of new product listings daily |
| **Nykaa, Purplle** | Beauty/fashion require consistent aesthetic |
| **D2C Brands** | Limited budget for professional shoots |
| **Real Estate Portals** | Property imagery at scale |
| **Food Delivery Apps** | Restaurant menu imagery |

---

## ✨ Features

### 🖼️ Tab 1: Text-to-Product
Generate professional product images from text descriptions with **5 photography styles**:
- **Studio White** — Clean commercial photography
- **Lifestyle** — Warm, natural lifestyle settings
- **Editorial** — High fashion, dramatic lighting
- **Flat Lay** — Top-down minimalist arrangements
- **Dark Mode** — Premium, moody studio shots

Powered by **Qwen 2.5-0.5B** prompt engineering + **Stable Diffusion v1.5** generation.

### ✨ Tab 2: Photo Enhancement
Upload raw product photos and get professional results:
- **Automatic background removal** (U2-Net via rembg)
- **5 background options**: white, light gray, black, gradient, warm gradient
- **Optional AI enhancement** via img2img pipeline
- **Before/after comparison** view

### 📦 Tab 3: Batch Studio
Process multiple products at once (currently capped at **50 rows per request** in the demo backend):
- **CSV upload** (product_name, description, category)
- **Consistent style** applied across all products
- **Retry-aware quality filtering** per image
- **ZIP export** with images + quality scores JSON

### 📊 Tab 4: Quality Dashboard
Multi-metric automated quality evaluation:
- **CLIP Score** — Text-image semantic relevance
- **Sharpness** — Laplacian variance (center-crop)
- **Visual Quality** — Composite aesthetic score (brightness, contrast, saturation)
- **Pass/Fail** — Configurable thresholds

---

## 🚀 Quick Start

### Option 1: Google Colab (Recommended)

> **Best for**: Free T4 GPU access, no local setup required.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](#)

### Option 2: Local Setup

```bash
# Clone the repository
git clone https://github.com/dewanshu0311/ai-visual-commerce-studio.git
cd ai-visual-commerce-studio

# Install dependencies
pip install -r requirements.txt

# Start the FastAPI backend (Terminal 1)
python -m uvicorn main:app --host 0.0.0.0 --port 8047

# Start the Gradio UI (Terminal 2)
python src/gradio_ui.py
```

Then open **http://localhost:8048** in your browser.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    AI VISUAL COMMERCE STUDIO                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐     ┌───────────────────┐    ┌─────────────────┐ │
│  │    INPUT      │     │    PROCESSING     │    │     OUTPUT      │ │
│  ├──────────────┤     ├───────────────────┤    ├─────────────────┤ │
│  │ Text Prompt  │────▶│ Qwen LLM          │───▶│ Product Images  │ │
│  │ Raw Photo    │────▶│ Stable Diffusion   │───▶│ Quality Scores  │ │
│  │ Batch CSV    │────▶│ U2-Net (BG Remove) │───▶│ ZIP Exports     │ │
│  └──────────────┘     └───────────────────┘    └─────────────────┘ │
│                              │                                      │
│                    ┌─────────┴──────────┐                          │
│                    │  QUALITY PIPELINE  │                          │
│                    ├────────────────────┤                          │
│                    │ CLIP Relevance     │                          │
│                    │ Laplacian Sharpness│                          │
│                    │ Aesthetic Composite│                          │
│                    │ Pass/Fail Filter   │                          │
│                    └────────────────────┘                          │
│                                                                     │
│           GRADIO UI (4 Tabs) ←──── FastAPI Backend                 │
└─────────────────────────────────────────────────────────────────────┘
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/generate` | Text-to-Product (style-aware) |
| `POST` | `/enhance` | Photo enhancement (BG removal + img2img) |
| `POST` | `/batch` | Batch processing (CSV → ZIP) |
| `POST` | `/score` | Standalone quality scoring |
| `GET` | `/` | Root metadata + deployment hints |
| `GET` | `/styles` | List available photography styles |
| `GET` | `/categories` | List product categories |
| `GET` | `/health` | Health check |

---

## 📁 Project Structure

```
ai-visual-commerce-studio/
├── main.py                          # FastAPI backend (4 endpoints)
├── config.ini                       # Model settings, thresholds, styles
├── requirements.txt                 # All dependencies
├── setup.py                         # Package setup
│
├── src/
│   ├── __init__.py
│   ├── gradio_ui.py                 # 4-tab Gradio interface
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── prompt_engineering.py    # Style-aware Qwen prompt engineering
│   │   └── llm.py                   # GGUF backend (legacy)
│   │
│   ├── image_gen/
│   │   ├── __init__.py
│   │   ├── generate.py              # SD v1.5 with xFormers + CPU offload
│   │   └── styles.py                # 5 photography style presets
│   │
│   ├── image_edit/
│   │   ├── __init__.py
│   │   └── edit.py                  # Img2Img editing (legacy)
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── background_removal.py    # U2-Net BG removal + compositing
│   │
│   ├── quality/
│   │   ├── __init__.py
│   │   ├── clip_scoring.py          # CLIP text-image relevance
│   │   ├── sharpness.py             # Laplacian variance (center crop)
│   │   ├── aesthetic.py             # PIL composite visual quality
│   │   └── orchestrator.py          # Multi-metric pipeline + batch eval
│   │
│   └── utils/
│       ├── __init__.py
│       └── vram.py                  # GPU memory management utilities
│
├── data/
│   └── sample_batch.csv             # Sample CSV for batch demo
│
├── EVALUATION.md                    # Metrics documentation + caveats
└── LICENSE                          # MIT License
```

---

## 📊 Evaluation

This project implements a rigorous multi-metric evaluation pipeline inspired by production ML systems. See [EVALUATION.md](EVALUATION.md) for detailed methodology.

### Primary Metrics

| Metric | Method | Target | Status |
|--------|--------|--------|--------|
| **CLIP Score** | raw CLIP cosine similarity | > 0.25 | ✅ Implemented |
| **Sharpness** | Laplacian variance (center crop) | > 100 | ✅ Implemented |
| **Visual Quality** | PIL composite (brightness + contrast + saturation) | > 5.0 | ✅ Implemented |
| **Auto-Retry** | up to 3 attempts on failed generations | enabled via `config.ini` | ✅ Implemented |

---

## 🔧 VRAM Management (T4 Optimized)

Designed to run on a **free Google Colab T4 GPU** (16GB VRAM):

| Component | VRAM | Strategy |
|-----------|------|----------|
| SD v1.5 (fp16) | ~3.5GB | `enable_model_cpu_offload()` |
| Qwen 2.5-0.5B | ~1GB | `device_map="auto"` |
| CLIP | ~0.5GB | Lazy loaded, unloaded after batch |
| U2-Net | ~0.5GB | Loaded on-demand via rembg |
| **Total** | **~6GB** | Well within 16GB limit ✓ |

Key optimizations:
- **xFormers** memory-efficient attention
- **CPU offloading** via `diffusers` native API
- **Lazy loading** — models loaded only when first needed
- **Explicit cleanup** — `torch.cuda.empty_cache()` after batch operations

> **Deployment note**: the current backend is optimized for Colab/demo usage. It does **not** yet include production auth, rate limiting, queue-based batch orchestration, or tenant isolation.

This repo now includes **lightweight in-process protections** suitable for single-instance demos:
- optional API key auth for heavy endpoints via `AIVCS_API_KEY`
- in-memory per-IP rate limiting for generation/score endpoints
- bounded concurrency for expensive generation tasks

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Image Generation** | Stable Diffusion v1.5 | txt2img + img2img |
| **Prompt Engineering** | Qwen 2.5-0.5B-Instruct | Style-aware prompt rewriting |
| **Quality Scoring** | CLIP ViT-B/32 | Text-image semantic relevance |
| **Background Removal** | U2-Net (rembg) | Automatic product isolation |
| **Sharpness** | OpenCV Laplacian | Image clarity measurement |
| **Visual Quality** | PIL/NumPy | Composite aesthetic scoring |
| **Backend** | FastAPI | REST API with CORS |
| **Frontend** | Gradio 4 | 4-tab professional UI |
| **Memory Mgmt** | xFormers + CPU Offload | T4 GPU optimization |

---

## ⚙️ Configuration

Edit `config.ini` to customize:

```ini
[Quality]
clip_threshold = 0.25        # Raw CLIP cosine similarity threshold
sharpness_threshold = 100     # Laplacian variance threshold
aesthetic_threshold = 5.0     # Visual quality score threshold
auto_regenerate = true        # Auto-retry on quality failure

[Generation]
inference_steps = 30          # Denoising steps (higher = better quality)
guidance_scale = 7.5          # CFG scale (higher = more prompt-adherent)
```

---

## 🔐 Security & Deployment Guidance

- Default CORS is local-development friendly; set `ALLOWED_ORIGINS` explicitly for any deployed environment.
- To protect heavy endpoints, set `AIVCS_API_KEY` and send it as `X-API-Key` (the Gradio UI will forward it automatically if the env var is set there too).
- Request throttling is in-memory only; it is suitable for demos/single-instance use, not distributed production clusters.
- `/batch` is synchronous and intended for small internal/demo workloads, not large-scale production ingestion.

### Recommended environment variables

```bash
# Optional auth for /generate, /enhance, /batch, /score
AIVCS_API_KEY=replace-with-a-secret

# CORS allow-list (comma separated)
ALLOWED_ORIGINS=http://127.0.0.1:8048,http://localhost:8048

# Simple in-process throttling
RATE_LIMIT_WINDOW_SEC=60
RATE_LIMIT_MAX_REQUESTS=12
HEAVY_ENDPOINT_MAX_CONCURRENCY=1

# Optional debugging during development only
DEBUG_EXCEPTIONS=false
```

### Smoke test

After starting the backend, you can verify core routes with:

```bash
python -m src.utils.smoke_test
```

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ as an NIAT Masterclass Project**

*Designed to run on Google Colab Free T4 GPU*

</div>
