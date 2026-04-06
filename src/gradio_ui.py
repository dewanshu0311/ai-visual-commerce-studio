"""
Gradio UI — AI Visual Commerce Studio

4-Tab Professional Interface:
  Tab 1: Text-to-Product    — Prompt → style → generate → quality score
  Tab 2: Photo Enhancement  — Upload → BG removal → enhance → compare
  Tab 3: Batch Studio       — CSV upload → batch process → ZIP download
  Tab 4: Quality Dashboard  — Score any image → visualize metrics

Run with: python src/gradio_ui.py
"""

import os
import io
import json
import tempfile
import logging
import configparser

import gradio as gr
import requests
from PIL import Image
import base64
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ──
_config = configparser.ConfigParser()
_config.read(os.path.join(os.path.dirname(__file__), "..", "config.ini"))
API_URL = _config.get("API", "url", fallback="http://localhost:8047")
API_KEY = os.getenv("AIVCS_API_KEY", "").strip()


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def b64_to_image(b64str):
    return Image.open(io.BytesIO(base64.b64decode(b64str)))


def request_headers() -> dict:
    """Attach API key automatically when backend protection is enabled."""
    return {"X-API-Key": API_KEY} if API_KEY else {}


def format_quality_text(quality: dict) -> str:
    """Format quality scores into readable markdown."""
    if not quality:
        return "No quality data"

    status = "✅ **PASS**" if quality.get("passed") else "❌ **FAIL**"
    details = quality.get("details", {})

    text = f"""### Quality Assessment: {status}

| Metric | Score | Status |
|--------|-------|--------|
| **CLIP Score** | {quality.get('clip_score', 'N/A')} | {'✅' if details.get('clip_pass') else '❌'} |
| **Sharpness** | {quality.get('sharpness', 'N/A')} | {'✅' if details.get('sharpness_pass') else '❌'} |
| **Aesthetic** | {quality.get('aesthetic', 'N/A')} | {'✅' if details.get('aesthetic_pass') else '❌'} |
"""
    return text


# ═══════════════════════════════════════════════════════════════════
# Tab 1: Text-to-Product
# ═══════════════════════════════════════════════════════════════════

def text_to_product(prompt, style, category):
    """Generate product image from text description."""
    if not prompt.strip():
        return None, "Please enter a product description.", ""

    try:
        resp = requests.post(
            f"{API_URL}/generate",
            data={"prompt": prompt, "style": style, "category": category},
            headers=request_headers(),
            timeout=600,
        )
        resp.raise_for_status()
        data = resp.json()

        img = b64_to_image(data["image"])
        quality_text = format_quality_text(data.get("quality", {}))

        return img, data["engineered_prompt"], quality_text

    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to backend. Start it with: python -m uvicorn main:app --port 8047", ""
    except Exception as e:
        return None, f"❌ Error: {str(e)}", ""


# ═══════════════════════════════════════════════════════════════════
# Tab 2: Photo Enhancement
# ═══════════════════════════════════════════════════════════════════

def enhance_photo(image, instruction, bg_type, remove_bg):
    """Enhance a product photo with BG removal and optional editing."""
    if image is None:
        return None, None, "Please upload an image first.", ""

    try:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        resp = requests.post(
            f"{API_URL}/enhance",
            files={"image": ("image.png", buf, "image/png")},
            headers=request_headers(),
            data={
                "instruction": instruction or "",
                "bg_type": bg_type,
                "remove_bg": str(remove_bg).lower(),
            },
            timeout=600,
        )
        resp.raise_for_status()
        data = resp.json()

        enhanced = b64_to_image(data["image"])
        quality_text = format_quality_text(data.get("quality", {}))

        return image, enhanced, data["engineered_prompt"], quality_text

    except requests.exceptions.ConnectionError:
        return image, None, "❌ Cannot connect to backend.", ""
    except Exception as e:
        return image, None, f"❌ Error: {str(e)}", ""


# ═══════════════════════════════════════════════════════════════════
# Tab 3: Batch Studio
# ═══════════════════════════════════════════════════════════════════

def process_batch(csv_file, style):
    """Process a CSV of products and return a ZIP download link."""
    if csv_file is None:
        return None, "Please upload a CSV file.", ""

    try:
        with open(csv_file.name, "rb") as csv_fh:
            resp = requests.post(
                f"{API_URL}/batch",
                files={"file": ("batch.csv", csv_fh, "text/csv")},
                headers=request_headers(),
                data={"style": style},
                timeout=1800,
            )
        resp.raise_for_status()

        # Save ZIP to temp file for download
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip", prefix="batch_results_")
        tmp.write(resp.content)
        tmp.close()

        # Try to extract summary from ZIP
        import zipfile
        summary_text = ""
        with zipfile.ZipFile(tmp.name, "r") as zf:
            if "quality_scores.json" in zf.namelist():
                scores = json.loads(zf.read("quality_scores.json"))
                s = scores.get("summary", {})
                summary_text = f"""### Batch Summary

| Metric | Value |
|--------|-------|
| **Total Images** | {s.get('total', 'N/A')} |
| **Passed** | {s.get('passed_count', 'N/A')} |
| **Failed** | {s.get('failed_count', 'N/A')} |
| **Pass Rate** | {s.get('pass_rate', 'N/A')}% |
| **Avg CLIP** | {s.get('avg_clip', 'N/A')} |
| **Avg Sharpness** | {s.get('avg_sharpness', 'N/A')} |
| **Avg Aesthetic** | {s.get('avg_aesthetic', 'N/A')} |
"""

        return tmp.name, "✅ Batch processing complete!", summary_text

    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to backend.", ""
    except Exception as e:
        return None, f"❌ Error: {str(e)}", ""


# ═══════════════════════════════════════════════════════════════════
# Tab 4: Quality Dashboard
# ═══════════════════════════════════════════════════════════════════

def score_single_image(image, prompt):
    """Score a single uploaded image against a text prompt."""
    if image is None:
        return "Please upload an image."

    try:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        resp = requests.post(
            f"{API_URL}/score",
            files={"image": ("image.png", buf, "image/png")},
            headers=request_headers(),
            data={"prompt": prompt or "product photo"},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()

        return format_quality_text(data.get("quality", {}))

    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to backend."
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ═══════════════════════════════════════════════════════════════════
# Build UI
# ═══════════════════════════════════════════════════════════════════

STYLES = ["Studio White", "Lifestyle", "Editorial", "Flat Lay", "Dark Mode"]
CATEGORIES = ["General", "Electronics", "Fashion", "Food & Beverage",
              "Beauty & Cosmetics", "Furniture", "Jewelry", "Shoes", "Toys"]
BG_TYPES = ["white", "light_gray", "black", "gradient", "warm_gradient"]


def build_ui():
    """Construct the 4-tab Gradio Blocks interface."""

    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif !important; }

    .gradio-container {
        max-width: 1200px !important;
        margin: 0 auto !important;
    }

    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2em;
        font-weight: 700;
        margin-bottom: 0.2em;
    }

    .sub-header {
        text-align: center;
        color: #6b7280;
        font-size: 1.1em;
        margin-bottom: 1.5em;
    }

    .quality-box {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px;
        background: #f9fafb;
    }

    .tab-label {
        font-weight: 600 !important;
        font-size: 1.05em !important;
    }
    """

    with gr.Blocks(
        title="AI Visual Commerce Studio",
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
    ) as demo:

        # ── Header ──
        gr.Markdown(
            "<div class='main-header'>🎨 AI Visual Commerce Studio</div>"
            "<div class='sub-header'>Multi-Modal Product Asset Generator · "
            "Powered by Stable Diffusion v1.5 + Qwen 2.5</div>"
        )

        with gr.Tabs():

            # ════════════════════════════════════════════
            # TAB 1: Text-to-Product
            # ════════════════════════════════════════════
            with gr.Tab("🖼️ Text-to-Product", elem_classes=["tab-label"]):
                gr.Markdown("**Generate professional product images from text descriptions.**")

                with gr.Row():
                    with gr.Column(scale=1):
                        t2p_prompt = gr.Textbox(
                            label="Product Description",
                            placeholder="e.g., A premium wireless noise-cancelling headphone in matte black finish",
                            lines=4,
                        )
                        with gr.Row():
                            t2p_style = gr.Dropdown(
                                choices=STYLES, value="Studio White", label="Photography Style"
                            )
                            t2p_category = gr.Dropdown(
                                choices=CATEGORIES, value="General", label="Product Category"
                            )
                        t2p_btn = gr.Button("🚀 Generate Image", variant="primary", size="lg")
                        t2p_engineered = gr.Textbox(
                            label="Engineered Prompt (LLM Output)", interactive=False, lines=3
                        )

                    with gr.Column(scale=1):
                        t2p_image = gr.Image(label="Generated Image", type="pil", height=400)
                        t2p_quality = gr.Markdown(label="Quality Score", elem_classes=["quality-box"])

                t2p_btn.click(
                    text_to_product,
                    inputs=[t2p_prompt, t2p_style, t2p_category],
                    outputs=[t2p_image, t2p_engineered, t2p_quality],
                )

            # ════════════════════════════════════════════
            # TAB 2: Photo Enhancement
            # ════════════════════════════════════════════
            with gr.Tab("✨ Photo Enhancement", elem_classes=["tab-label"]):
                gr.Markdown("**Upload a product photo → remove background → enhance quality.**")

                with gr.Row():
                    with gr.Column(scale=1):
                        pe_upload = gr.Image(label="Upload Product Photo", type="pil", height=300)
                        pe_bg_type = gr.Dropdown(
                            choices=BG_TYPES, value="white", label="Target Background"
                        )
                        pe_remove_bg = gr.Checkbox(label="Remove Background (U2-Net)", value=True)
                        pe_instruction = gr.Textbox(
                            label="Enhancement Instructions (optional)",
                            placeholder="e.g., Make the lighting more dramatic",
                            lines=2,
                        )
                        pe_btn = gr.Button("✨ Enhance Photo", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        with gr.Row():
                            pe_original = gr.Image(label="Original", type="pil", height=250)
                            pe_enhanced = gr.Image(label="Enhanced", type="pil", height=250)
                        pe_engineered = gr.Textbox(label="Enhancement Prompt", interactive=False, lines=2)
                        pe_quality = gr.Markdown(label="Quality Score", elem_classes=["quality-box"])

                pe_btn.click(
                    enhance_photo,
                    inputs=[pe_upload, pe_instruction, pe_bg_type, pe_remove_bg],
                    outputs=[pe_original, pe_enhanced, pe_engineered, pe_quality],
                )

            # ════════════════════════════════════════════
            # TAB 3: Batch Studio
            # ════════════════════════════════════════════
            with gr.Tab("📦 Batch Studio", elem_classes=["tab-label"]):
                gr.Markdown(
                    "**Upload a CSV file with product descriptions → generate all images in batch.**\n\n"
                    "CSV format: `product_name, description, category` (category is optional)"
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        batch_csv = gr.File(label="Upload CSV", file_types=[".csv"])
                        batch_style = gr.Dropdown(
                            choices=STYLES, value="Studio White", label="Photography Style (applied to all)"
                        )
                        batch_btn = gr.Button("📦 Process Batch", variant="primary", size="lg")
                        batch_status = gr.Textbox(label="Status", interactive=False)

                    with gr.Column(scale=1):
                        batch_download = gr.File(label="Download Results (ZIP)")
                        batch_summary = gr.Markdown(label="Batch Summary", elem_classes=["quality-box"])

                batch_btn.click(
                    process_batch,
                    inputs=[batch_csv, batch_style],
                    outputs=[batch_download, batch_status, batch_summary],
                )

            # ════════════════════════════════════════════
            # TAB 4: Quality Dashboard
            # ════════════════════════════════════════════
            with gr.Tab("📊 Quality Dashboard", elem_classes=["tab-label"]):
                gr.Markdown(
                    "**Upload any image to evaluate its quality against a text prompt.**\n\n"
                    "Metrics: CLIP relevance score, Sharpness (Laplacian), Visual Quality (composite)"
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        qd_image = gr.Image(label="Upload Image to Score", type="pil", height=300)
                        qd_prompt = gr.Textbox(
                            label="Reference Prompt",
                            placeholder="e.g., professional product photo of wireless headphones",
                            lines=2,
                        )
                        qd_btn = gr.Button("📊 Evaluate Quality", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        qd_results = gr.Markdown(
                            label="Quality Results",
                            elem_classes=["quality-box"],
                            value="Upload an image and click Evaluate to see quality metrics.",
                        )

                qd_btn.click(
                    score_single_image,
                    inputs=[qd_image, qd_prompt],
                    outputs=[qd_results],
                )

        # ── Footer ──
        gr.Markdown(
            "<div style='text-align:center; color:#9ca3af; margin-top:2em; font-size:0.9em;'>"
            "AI Visual Commerce Studio v2.0 · Built with Stable Diffusion v1.5, Qwen 2.5, CLIP, U2-Net<br>"
            "NIAT Masterclass Project · Designed for Google Colab T4 GPU"
            "</div>"
        )

    return demo


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo = build_ui()
    # share=True generates a public gradio.live URL (needed for Colab)
    # Set GRADIO_SHARE=true in Colab, leave unset for local development
    _share = os.getenv("GRADIO_SHARE", "false").lower() == "true"
    demo.launch(server_port=8048, server_name="0.0.0.0", share=_share)
