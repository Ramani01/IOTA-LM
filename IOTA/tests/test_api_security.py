"""Security tests for private API key authentication and loopback binding."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from iota.api.server import IOTAAPIHandler, load_or_create_api_key, run_server


class _DummyHandler:
    """Lightweight stub exercising IOTAAPIHandler._is_authorized."""

    def __init__(self, headers: dict[str, str], api_key: str) -> None:
        self.headers = headers
        self.api_key = api_key

    _is_authorized = IOTAAPIHandler._is_authorized


def test_api_key_generation_and_env_override(tmp_path, monkeypatch):
    key_file = tmp_path / ".iota_api_key"
    monkeypatch.delenv("IOTA_API_KEY", raising=False)

    generated = load_or_create_api_key(str(key_file))
    assert len(generated) >= 32
    assert key_file.exists()
    assert load_or_create_api_key(str(key_file)) == generated

    monkeypatch.setenv("IOTA_API_KEY", "env-secret-key-123")
    assert load_or_create_api_key(str(key_file)) == "env-secret-key-123"


def test_api_key_constant_time_auth():
    secret = "super-secret-token-xyz"
    assert _DummyHandler({"Authorization": f"Bearer {secret}"}, secret)._is_authorized() is True
    assert _DummyHandler({"X-API-Key": secret}, secret)._is_authorized() is True
    assert _DummyHandler({"Authorization": "Bearer wrong"}, secret)._is_authorized() is False
    assert _DummyHandler({}, secret)._is_authorized() is False


def test_refuses_public_bind_by_default(monkeypatch):
    monkeypatch.delenv("IOTA_ALLOW_PUBLIC_BIND", raising=False)
    assert run_server(host="0.0.0.0", port=8080) == 1
