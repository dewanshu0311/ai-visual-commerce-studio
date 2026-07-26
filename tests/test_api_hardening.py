"""Tests for the FastAPI layer's input validation, auth, and rate limiting.

These cover the security-relevant code paths that do not require model weights,
so they run on CPU-only CI without torch or diffusers installed.
"""

import base64
import io

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.requests import Request

import main


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Rate-limit state is module-global; isolate it between tests."""
    main._request_history.clear()
    yield
    main._request_history.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


def make_request(ip: str = "203.0.113.7", headers: list | None = None) -> Request:
    """Build a minimal ASGI request for helpers that need one."""
    return Request({"type": "http", "headers": headers or [], "client": (ip, 12345)})


class TestLightweightEndpoints:
    """These must never trigger model loading — that is the point of lazy imports."""

    def test_health(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_root_reports_rate_limit_config(self, client):
        body = client.get("/").json()
        assert body["status"] == "ok"
        assert body["rate_limit"]["max_requests"] == main.RATE_LIMIT_MAX_REQUESTS

    def test_styles_endpoint_matches_registry(self, client):
        from src.image_gen.styles import get_all_style_names

        assert client.get("/styles").json()["styles"] == get_all_style_names()

    def test_categories_endpoint(self, client):
        assert "General" in client.get("/categories").json()["categories"]


class TestValidationRunsBeforeModelLoad:
    """Heavy endpoints must reject malformed input *before* the lazy model import.

    These tests double as proof that the import is genuinely lazy: they pass in an
    environment with no torch/diffusers installed, which is only possible if the
    rejection path never calls _get_modules().
    """

    def test_modules_are_not_loaded_at_import_time(self):
        assert main._modules is None, "importing main must not pull in the model stack"

    def test_generate_rejects_empty_prompt_without_loading_models(self, client):
        assert client.post("/generate", data={"prompt": "   "}).status_code == 400
        assert main._modules is None

    def test_generate_rejects_overlong_prompt_without_loading_models(self, client):
        payload = {"prompt": "x" * (main.MAX_PROMPT_CHARS + 1)}
        assert client.post("/generate", data=payload).status_code == 400
        assert main._modules is None

    def test_enhance_rejects_bad_bg_type_without_loading_models(self, client):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(buf, format="PNG")
        resp = client.post(
            "/enhance",
            data={"bg_type": "neon_pink"},
            files={"image": ("p.png", buf.getvalue(), "image/png")},
        )
        assert resp.status_code == 400
        assert main._modules is None

    def test_score_rejects_non_image_without_loading_models(self, client):
        resp = client.post(
            "/score",
            data={"prompt": "a mug"},
            files={"image": ("p.png", b"not an image", "image/png")},
        )
        assert resp.status_code == 400
        assert main._modules is None

    def test_batch_rejects_bad_csv_without_loading_models(self, client):
        resp = client.post(
            "/batch",
            data={"style": "Studio White"},
            files={"file": ("p.csv", b"wrong,columns\n1,2\n", "text/csv")},
        )
        assert resp.status_code == 400
        assert main._modules is None


class TestTextValidation:
    def test_rejects_empty_when_required(self):
        with pytest.raises(HTTPException) as exc:
            main._clean_text("   ", "prompt")
        assert exc.value.status_code == 400

    def test_allows_empty_when_permitted(self):
        assert main._clean_text("", "instruction", allow_empty=True) == ""

    def test_strips_surrounding_whitespace(self):
        assert main._clean_text("  a chair  ", "prompt") == "a chair"

    def test_rejects_overlong_input(self):
        with pytest.raises(HTTPException) as exc:
            main._clean_text("x" * (main.MAX_PROMPT_CHARS + 1), "prompt")
        assert exc.value.status_code == 400

    def test_accepts_input_at_exact_limit(self):
        text = "x" * main.MAX_PROMPT_CHARS
        assert main._clean_text(text, "prompt") == text


class TestImageValidation:
    def test_rejects_non_image_bytes(self):
        with pytest.raises(HTTPException) as exc:
            main._load_validated_image(b"this is definitely not a png", "image")
        assert exc.value.status_code == 400

    def test_rejects_truncated_image(self):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
        with pytest.raises(HTTPException):
            main._load_validated_image(buf.getvalue()[:20], "image")

    def test_accepts_valid_png_and_converts_to_rgb(self):
        buf = io.BytesIO()
        Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(buf, format="PNG")
        img = main._load_validated_image(buf.getvalue(), "image")
        assert img.mode == "RGB"

    def test_decompression_bomb_guard_is_configured(self):
        """Pillow's global guard must stay set, or huge uploads can exhaust memory."""
        assert Image.MAX_IMAGE_PIXELS == 25_000_000

    def test_base64_roundtrip(self):
        img = Image.new("RGB", (8, 8), "blue")
        decoded = Image.open(io.BytesIO(base64.b64decode(main.pil_to_base64(img))))
        assert decoded.size == (8, 8)


class TestRateLimiting:
    def test_allows_traffic_under_the_limit(self):
        req = make_request()
        for _ in range(main.RATE_LIMIT_MAX_REQUESTS):
            main._enforce_rate_limit(req)

    def test_blocks_with_429_once_limit_exceeded(self):
        req = make_request()
        for _ in range(main.RATE_LIMIT_MAX_REQUESTS):
            main._enforce_rate_limit(req)
        with pytest.raises(HTTPException) as exc:
            main._enforce_rate_limit(req)
        assert exc.value.status_code == 429

    def test_limits_are_tracked_per_client(self):
        """One noisy IP must not exhaust another client's budget."""
        noisy = make_request(ip="198.51.100.1")
        for _ in range(main.RATE_LIMIT_MAX_REQUESTS):
            main._enforce_rate_limit(noisy)
        main._enforce_rate_limit(make_request(ip="198.51.100.2"))  # must not raise

    def test_honours_x_forwarded_for(self):
        """Behind a proxy, identity comes from the first XFF hop."""
        headers = [(b"x-forwarded-for", b"192.0.2.55, 10.0.0.1")]
        assert main._client_identifier(make_request(headers=headers)) == "192.0.2.55"


class TestApiKeyAuth:
    def test_open_access_when_no_key_configured(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "")
        main._validate_api_key(None, None)  # must not raise

    def test_rejects_missing_key_when_configured(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "s3cret")
        with pytest.raises(HTTPException) as exc:
            main._validate_api_key(None, None)
        assert exc.value.status_code == 401

    def test_accepts_x_api_key_header(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "s3cret")
        main._validate_api_key("s3cret", None)

    def test_accepts_bearer_token(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "s3cret")
        main._validate_api_key(None, "Bearer s3cret")

    def test_bearer_scheme_is_case_insensitive(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "s3cret")
        main._validate_api_key(None, "bearer s3cret")

    def test_rejects_wrong_key(self, monkeypatch):
        monkeypatch.setattr(main, "API_KEY", "s3cret")
        with pytest.raises(HTTPException):
            main._validate_api_key("wrong", None)


class TestErrorDisclosure:
    def test_internal_errors_are_masked_by_default(self, monkeypatch):
        """Stack traces must not leak to clients unless explicitly debugging."""
        monkeypatch.setattr(main, "DEBUG_EXCEPTIONS", False)
        assert "secret/path.py" not in main._internal_error_detail(RuntimeError("secret/path.py"))

    def test_debug_flag_surfaces_detail(self, monkeypatch):
        monkeypatch.setattr(main, "DEBUG_EXCEPTIONS", True)
        assert main._internal_error_detail(RuntimeError("boom")) == "boom"


class TestConcurrencyGuard:
    def test_second_concurrent_slot_is_refused(self, monkeypatch):
        """Bounded concurrency protects a single T4 from parallel generations."""
        import threading

        monkeypatch.setattr(main, "_heavy_request_semaphore", threading.BoundedSemaphore(1))
        with main._acquire_heavy_slot(), pytest.raises(HTTPException) as exc, main._acquire_heavy_slot():
            pass
        assert exc.value.status_code == 429

    def test_slot_is_released_after_use(self, monkeypatch):
        import threading

        monkeypatch.setattr(main, "_heavy_request_semaphore", threading.BoundedSemaphore(1))
        with main._acquire_heavy_slot():
            pass
        with main._acquire_heavy_slot():  # must be reusable
            pass
