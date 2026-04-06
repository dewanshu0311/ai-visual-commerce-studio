"""
Photography Style Presets — AI Visual Commerce Studio

Each style defines:
  - positive: tokens appended to the SD prompt for this visual style
  - negative: tokens used as negative_prompt to avoid unwanted artifacts

These are injected by the prompt engineering module before generation.
"""

STYLES = {
    "Studio White": {
        "positive": (
            "professional product photography, clean white background, "
            "studio lighting, softbox, sharp focus, high detail, "
            "commercial photography style, centered composition, 8k"
        ),
        "negative": (
            "dark, cluttered, shadows, outdoor, blurry, low quality, "
            "watermark, text, deformed, ugly, noisy"
        ),
    },
    "Lifestyle": {
        "positive": (
            "lifestyle product photography, natural lighting, warm tones, "
            "cozy home setting, inviting atmosphere, shallow depth of field, "
            "professional editorial, bokeh background, aesthetically pleasing"
        ),
        "negative": (
            "white background, artificial, harsh shadows, low quality, "
            "blurry, watermark, text, deformed"
        ),
    },
    "Editorial": {
        "positive": (
            "editorial fashion photography, high fashion, dramatic lighting, "
            "bold composition, magazine cover style, professional studio, "
            "cinematic color grading, high contrast, glamorous"
        ),
        "negative": (
            "casual, snapshot, low quality, amateur, dark background, "
            "blurry, deformed, watermark, text"
        ),
    },
    "Flat Lay": {
        "positive": (
            "flat lay product photography, top-down view, organized arrangement, "
            "clean background, minimalist aesthetic, lifestyle blog style, "
            "pastel tones, symmetrical layout, styled props"
        ),
        "negative": (
            "people, messy, dark, cluttered, angled perspective, "
            "blurry, low quality, watermark, text"
        ),
    },
    "Dark Mode": {
        "positive": (
            "premium dark product photography, moody lighting, dramatic shadows, "
            "luxury aesthetic, high contrast, professional dark studio, "
            "rim lighting, sleek, noir atmosphere, elegant"
        ),
        "negative": (
            "white background, bright, flat, low contrast, amateur, "
            "washed out, blurry, deformed, watermark, text"
        ),
    },
}

# Product category hints for prompt engineering
PRODUCT_CATEGORIES = {
    "Electronics": "sleek metallic surface, tech product, modern design",
    "Fashion": "fabric texture, clothing, wearable, apparel",
    "Food & Beverage": "appetizing, fresh, culinary, food styling",
    "Beauty & Cosmetics": "luxury packaging, cosmetic product, elegant",
    "Furniture": "interior design, home decor, wood grain, upholstery",
    "Jewelry": "gemstone, precious metal, sparkle, macro detail",
    "Shoes": "footwear, sneaker, sole detail, leather texture",
    "Toys": "playful, colorful, child-safe, fun",
    "General": "",
}


def get_style_preset(style_name: str) -> dict:
    """
    Get positive and negative prompt tokens for a photography style.

    Args:
        style_name: One of the keys in STYLES dict.

    Returns:
        dict with 'positive' and 'negative' keys.
    """
    return STYLES.get(style_name, STYLES["Studio White"])


def get_category_hint(category: str) -> str:
    """
    Get additional prompt tokens based on product category.

    Args:
        category: One of the keys in PRODUCT_CATEGORIES dict.

    Returns:
        str: Category-specific prompt additions.
    """
    return PRODUCT_CATEGORIES.get(category, "")


def get_all_style_names() -> list:
    """Return list of available style names."""
    return list(STYLES.keys())


def get_all_category_names() -> list:
    """Return list of available product categories."""
    return list(PRODUCT_CATEGORIES.keys())
