<div align="center">

# 🎨 AI Visual Commerce Studio

### Multi-Modal Product Asset Generator

[![CI](https://github.com/dewanshu0311/ai-visual-commerce-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/dewanshu0311/ai-visual-commerce-studio/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue.svg?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

[![Stable Diffusion](https://img.shields.io/badge/Stable%20Diffusion-v1.5-8A2BE2.svg)](https://huggingface.co/runwayml/stable-diffusion-v1-5)
[![Qwen 2.5](https://img.shields.io/badge/Qwen-2.5--0.5B--Instruct-00C853.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-FF6D00.svg)](https://huggingface.co/openai/clip-vit-base-patch32)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-4.x-F97316.svg)](https://gradio.app)

**An end-to-end AI system that transforms raw product photos and text descriptions into professional e-commerce imagery with automated quality scoring, brand consistency enforcement, and batch processing.**

<a href="https://colab.research.google.com/github/dewanshu0311/ai-visual-commerce-studio/blob/main/Run_on_Colab.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" height="28">
</a>

[Showcase](#-sample-output) · [Features](#-features) · [Quick Start](#-quick-start) · [Architecture](#-system-architecture) · [Evaluation](#-evaluation) · [Tech Stack](#-tech-stack)

</div>

---

## 🖼️ Sample Output

Generated end-to-end by the **Qwen 2.5-0.5B → Stable Diffusion v1.5** pipeline on a free
T4 GPU. Each caption is the *raw one-line product description* fed into the system —
the LLM expanded it into a full photography prompt before generation.

<table>
  <tr>
    <td width="25%"><img src="assets/showcase/01-red-wireless.jpg" alt="Red wireless headphones on a white background"><sub>red wireless headphones on a white background</sub></td>
    <td width="25%"><img src="assets/showcase/11-vintage-camera.jpg" alt="Vintage camera on an old wooden table"><sub>vintage camera on an old wooden table</sub></td>
    <td width="25%"><img src="assets/showcase/07-sunglasses-sandy.jpg" alt="Sunglasses resting on a sandy beach"><sub>sunglasses resting on a sandy beach</sub></td>
    <td width="25%"><img src="assets/showcase/12-pair-gold.jpg" alt="Pair of gold earrings on velvet fabric"><sub>pair of gold earrings on velvet fabric</sub></td>
  </tr>
  <tr>
    <td><img src="assets/showcase/14-chocolate-cake.jpg" alt="Chocolate cake slice on a white plate"><sub>chocolate cake slice on a white plate</sub></td>
    <td><img src="assets/showcase/15-acoustic-guitar.jpg" alt="Acoustic guitar leaning against a brick wall"><sub>acoustic guitar leaning against a brick wall</sub></td>
    <td><img src="assets/showcase/03-stainless-steel.jpg" alt="Stainless steel water bottle in a forest setting"><sub>stainless steel water bottle in a forest setting</sub></td>
    <td><img src="assets/showcase/09-scented-candle.jpg" alt="Scented candle glowing in a dark room"><sub>scented candle glowing in a dark room</sub></td>
  </tr>
  <tr>
    <td><img src="assets/showcase/05-black-smartwatch.jpg" alt="Black smartwatch displayed on a wrist"><sub>black smartwatch displayed on a wrist</sub></td>
    <td><img src="assets/showcase/02-leather-wallet.jpg" alt="Leather wallet with gold stitching on a marble surface"><sub>leather wallet with gold stitching on marble</sub></td>
    <td><img src="assets/showcase/10-potted-succulent.jpg" alt="Potted succulent plant on a windowsill"><sub>potted succulent plant on a windowsill</sub></td>
    <td><img src="assets/showcase/04-white-running.jpg" alt="White running shoes on a wooden floor"><sub>white running shoes on a wooden floor</sub></td>
  </tr>
</table>

<sub>Full 15-product set in <a href="assets/showcase/">assets/showcase/</a>. Source descriptions: <a href="data/product_descriptions.csv">data/product_descriptions.csv</a>.</sub>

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

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dewanshu0311/ai-visual-commerce-studio/blob/main/Run_on_Colab.ipynb)

The notebook clones this repo, installs dependencies, starts the FastAPI backend, and
launches the Gradio UI with a public share URL — no local setup required.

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

```mermaid
flowchart LR
    subgraph Client["🖥️ Gradio UI — 4 Tabs"]
        T1["Text-to-Product"]
        T2["Photo Enhancement"]
        T3["Batch Studio"]
        T4["Quality Dashboard"]
    end

    subgraph API["⚡ FastAPI Backend"]
        direction TB
        GUARD["Auth · Rate Limit · Bounded Concurrency"]
        VAL["Input Validation<br/>runs before model load"]
        GUARD --> VAL
    end

    subgraph Models["🧠 Model Layer — lazy loaded"]
        QWEN["Qwen 2.5-0.5B<br/>prompt engineering"]
        SD["Stable Diffusion v1.5<br/>txt2img · img2img"]
        U2["U2-Net<br/>background removal"]
    end

    subgraph QA["📊 Quality Pipeline"]
        direction TB
        CLIP["CLIP relevance"]
        SHARP["Laplacian sharpness"]
        AES["Aesthetic composite"]
        GATE{"All thresholds<br/>passed?"}
        CLIP --> GATE
        SHARP --> GATE
        AES --> GATE
    end

    OUT["📦 Images · Quality Scores · ZIP Export"]

    Client --> API
    VAL --> QWEN --> SD
    VAL --> U2 --> SD
    SD --> QA
    GATE -->|pass| OUT
    GATE -->|fail| RETRY["Retry — up to 3x<br/>best candidate wins"]
    RETRY --> SD

    style Client fill:#1e3a5f,stroke:#4a90d9,color:#fff
    style API fill:#1a4d3e,stroke:#2ea884,color:#fff
    style Models fill:#4a2545,stroke:#a855f7,color:#fff
    style QA fill:#5c3a1e,stroke:#f97316,color:#fff
    style OUT fill:#1e3a5f,stroke:#4a90d9,color:#fff
    style GATE fill:#3d3d1e,stroke:#eab308,color:#fff
    style RETRY fill:#5c1e1e,stroke:#ef4444,color:#fff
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
├── main.py                          # FastAPI backend (8 routes)
├── config.ini                       # Model settings, thresholds, styles
├── requirements.txt                 # Runtime dependencies
├── requirements-dev.txt             # Test-only dependencies (no torch)
├── pytest.ini / ruff.toml           # Test + lint configuration
├── setup.py                         # Package setup
├── Run_on_Colab.ipynb               # One-click Colab runner
│
├── src/
│   ├── __init__.py
│   ├── gradio_ui.py                 # 4-tab Gradio interface
│   │
│   ├── llm/
│   │   ├── prompt_engineering.py    # Style-aware Qwen prompt engineering
│   │   └── llm.py                   # Alternate GGUF backend (config: backend = llama)
│   │
│   ├── image_gen/
│   │   ├── generate.py              # SD v1.5 txt2img + img2img, xFormers + CPU offload
│   │   └── styles.py                # 5 photography style presets
│   │
│   ├── preprocessing/
│   │   └── background_removal.py    # U2-Net BG removal + compositing
│   │
│   ├── quality/
│   │   ├── clip_scoring.py          # CLIP text-image relevance
│   │   ├── sharpness.py             # Laplacian variance (center crop)
│   │   ├── aesthetic.py             # PIL composite visual quality
│   │   └── orchestrator.py          # Multi-metric pipeline + retry logic
│   │
│   └── utils/
│       ├── vram.py                  # GPU memory management utilities
│       └── smoke_test.py            # Live-backend route check
│
├── tests/                           # CPU-only pytest suite (55 tests)
│   ├── conftest.py                  # Synthetic image fixtures
│   ├── test_api_hardening.py        # Validation, auth, rate limiting, concurrency
│   ├── test_quality_metrics.py      # Sharpness + aesthetic scoring
│   └── test_styles.py               # Style/category registry
│
├── assets/showcase/                 # Generated sample imagery for the README
│
├── data/
│   ├── product_descriptions.csv     # 15 source descriptions behind the showcase
│   └── sample_batch.csv             # Sample CSV for batch demo
│
├── .github/workflows/ci.yml         # Tests on Python 3.10/3.11/3.12 + ruff lint
├── EVALUATION.md                    # Metrics documentation + caveats
└── LICENSE                          # MIT License
```

---

## 🧪 Testing

The suite deliberately excludes `torch` and `diffusers`, so it runs on CPU-only CI in
seconds rather than pulling multi-gigabyte model stacks. It covers the logic that can be
verified without weights — request validation, API-key auth, rate limiting, the bounded
concurrency guard, error-message redaction, and the two non-CLIP quality metrics.

```bash
pip install -r requirements-dev.txt
pytest
```

```
tests/test_api_hardening.py ......................  [ 40%]
tests/test_quality_metrics.py .................     [ 71%]
tests/test_styles.py ..............                 [100%]
55 passed
```

CI runs the same suite across Python 3.10, 3.11 and 3.12 plus a `ruff` lint pass on
every push and pull request.

To exercise the model-dependent paths, start the backend and run the live smoke test:

```bash
python -m src.utils.smoke_test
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

See [Testing](#-testing) for the automated suite and the live smoke test.

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ as an NIAT Masterclass Project**

*Designed to run on Google Colab Free T4 GPU*

</div>
