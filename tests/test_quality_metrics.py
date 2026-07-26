"""Tests for the quality-scoring pipeline (sharpness + composite aesthetic)."""

from PIL import Image

from src.quality.aesthetic import (
    compute_brightness,
    compute_colorfulness,
    compute_contrast,
    compute_saturation,
    compute_visual_quality_score,
)
from src.quality.sharpness import compute_sharpness


class TestSharpness:
    def test_sharp_scores_higher_than_blurry(self, sharp_image, blurry_image):
        """The core property: Laplacian variance must separate sharp from blurred."""
        assert compute_sharpness(sharp_image) > compute_sharpness(blurry_image)

    def test_blurry_falls_below_default_threshold(self, blurry_image):
        """A heavily blurred image should fail the documented threshold of 100."""
        assert compute_sharpness(blurry_image) < 100

    def test_flat_image_has_near_zero_variance(self, mid_gray_image):
        assert compute_sharpness(mid_gray_image) < 1.0

    def test_handles_image_smaller_than_crop_window(self):
        """Center-crop is min(256, w, h), so sub-256px images must not crash."""
        tiny = Image.new("RGB", (64, 48), "white")
        assert compute_sharpness(tiny) >= 0.0

    def test_returns_plain_float(self, sharp_image):
        assert isinstance(compute_sharpness(sharp_image), float)


class TestAestheticComponents:
    def test_brightness_of_known_gray(self, mid_gray_image):
        assert compute_brightness(mid_gray_image) == 135.0

    def test_brightness_extremes(self):
        assert compute_brightness(Image.new("RGB", (32, 32), "black")) == 0.0
        assert compute_brightness(Image.new("RGB", (32, 32), "white")) == 255.0

    def test_flat_image_has_zero_contrast(self, mid_gray_image):
        assert compute_contrast(mid_gray_image) == 0.0

    def test_gray_is_unsaturated_red_is_saturated(self, mid_gray_image):
        assert compute_saturation(mid_gray_image) == 0.0
        assert compute_saturation(Image.new("RGB", (32, 32), (255, 0, 0))) > 200

    def test_colorfulness_ranks_vivid_above_gray(self, mid_gray_image):
        vivid = Image.new("RGB", (64, 64))
        vivid.paste(Image.new("RGB", (32, 64), (255, 0, 0)), (0, 0))
        vivid.paste(Image.new("RGB", (32, 64), (0, 0, 255)), (32, 0))
        assert compute_colorfulness(vivid) > compute_colorfulness(mid_gray_image)


class TestVisualQualityScore:
    def test_score_stays_within_documented_range(self, sharp_image, blurry_image, mid_gray_image):
        """EVALUATION.md documents a 0-10 scale; every input must respect it."""
        for img in (sharp_image, blurry_image, mid_gray_image):
            score = compute_visual_quality_score(img)
            assert 0.0 <= score <= 10.0

    def test_flat_gray_scores_poorly(self, mid_gray_image):
        """Zero contrast + zero saturation => only the brightness term contributes."""
        # brightness is exactly 135 (perfect), so 10.0 * 0.20 weight = 2.0
        assert compute_visual_quality_score(mid_gray_image) == 2.0

    def test_pure_black_scores_near_zero(self):
        assert compute_visual_quality_score(Image.new("RGB", (64, 64), "black")) < 1.0

    def test_alias_matches_primary_function(self, sharp_image):
        from src.quality.aesthetic import compute_aesthetic_score

        assert compute_aesthetic_score(sharp_image) == compute_visual_quality_score(sharp_image)
