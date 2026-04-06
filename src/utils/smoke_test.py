"""
Lightweight backend smoke checks for AI Visual Commerce Studio.

Usage (from project root directory):
    cd ai-visual-commerce-studio
    python -m src.utils.smoke_test

  Or directly:
    python src/utils/smoke_test.py

Environment variables:
    AIVCS_BASE_URL   Base URL of the backend (default: http://127.0.0.1:8047)
    AIVCS_API_KEY    Optional API key for protected heavy endpoints
"""

from __future__ import annotations

import json
import os
import sys
from urllib import error, request


BASE_URL = os.getenv("AIVCS_BASE_URL", "http://127.0.0.1:8047").rstrip("/")
API_KEY = os.getenv("AIVCS_API_KEY", "").strip()


def _fetch(path: str) -> tuple[int, str]:
    req = request.Request(f"{BASE_URL}{path}")
    if API_KEY:
        req.add_header("X-API-Key", API_KEY)

    try:
        with request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode()
    except error.HTTPError as exc:
        body = exc.read().decode() if exc.fp else ""
        return exc.code, body


def main() -> int:
    checks = ["/", "/health", "/styles", "/categories"]
    failures = []

    for path in checks:
        status, body = _fetch(path)
        print(f"{path} -> {status}")
        try:
            parsed = json.loads(body)
            print(json.dumps(parsed, indent=2)[:400])
        except json.JSONDecodeError:
            print(body[:400])

        if status >= 400:
            failures.append((path, status))

    if failures:
        print("\nSmoke test failed:", failures)
        return 1

    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())