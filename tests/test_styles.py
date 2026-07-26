"""Tests for the photography style preset registry."""

import pytest

from src.image_gen.styles import (
    PRODUCT_CATEGORIES,
    STYLES,
    get_all_category_names,
    get_all_style_names,
    get_category_hint,
    get_style_preset,
)

DOCUMENTED_STYLES = ["Studio White", "Lifestyle", "Editorial", "Flat Lay", "Dark Mode"]


class TestStyleRegistry:
    def test_readme_documented_styles_all_exist(self):
        """README advertises exactly these five styles — keep them in sync."""
        assert get_all_style_names() == DOCUMENTED_STYLES

    @pytest.mark.parametrize("style", DOCUMENTED_STYLES)
    def test_every_style_defines_both_prompt_halves(self, style):
        preset = get_style_preset(style)
        assert preset["positive"].strip()
        assert preset["negative"].strip()

    def test_unknown_style_falls_back_to_studio_white(self):
        """get_style_preset must never raise — the API passes user input straight in."""
        assert get_style_preset("Nonexistent Style") == STYLES["Studio White"]

    def test_fallback_handles_empty_and_none(self):
        assert get_style_preset("") == STYLES["Studio White"]
        assert get_style_preset(None) == STYLES["Studio White"]


class TestCategoryHints:
    def test_documented_categories_present(self):
        for expected in ("Electronics", "Fashion", "Jewelry", "General"):
            assert expected in get_all_category_names()

    def test_general_category_adds_no_tokens(self):
        assert get_category_hint("General") == ""

    def test_unknown_category_returns_empty_string(self):
        assert get_category_hint("Not A Category") == ""

    def test_known_category_returns_tokens(self):
        assert "gemstone" in get_category_hint("Jewelry")

    def test_all_category_values_are_strings(self):
        assert all(isinstance(v, str) for v in PRODUCT_CATEGORIES.values())
