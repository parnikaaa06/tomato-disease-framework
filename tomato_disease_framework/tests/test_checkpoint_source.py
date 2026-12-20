from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

import app.checkpoint_source as checkpoint_source


class FakeResponse:
    def __init__(self, content: bytes, final_url: str = "https://models.example/checkpoint") -> None:
        self.content = content
        self.offset = 0
        self.final_url = final_url

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def geturl(self) -> str:
        return self.final_url

    def read(self, size: int) -> bytes:
        chunk = self.content[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


def _settings(content: bytes, token: str = "secret-token") -> dict[str, str]:
    return {
        "TDF_CHECKPOINT_URL": "https://models.example/checkpoint",
        "TDF_CHECKPOINT_TOKEN": token,
        "TDF_CHECKPOINT_SHA256": hashlib.sha256(content).hexdigest(),
    }


def test_unconfigured_checkpoint_uses_existing_loader_default():
    assert checkpoint_source.resolve_checkpoint_path({}) is None


def test_configured_local_checkpoint_path_resolves_from_project_root(tmp_path: Path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")

    result = checkpoint_source.resolve_checkpoint_path(
        {"TDF_CHECKPOINT_PATH": "model.pt"},
        tmp_path,
    )

    assert result == checkpoint.resolve()


def test_environment_checkpoint_path_is_supported_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setenv("TDF_CHECKPOINT_PATH", str(checkpoint))

    assert checkpoint_source.resolve_checkpoint_path({}) == checkpoint.resolve()


def test_missing_configured_path_fails_with_safe_setup_message(tmp_path: Path):
    with pytest.raises(
        checkpoint_source.CheckpointSourceError,
        match="not available in this runtime",
    ):
        checkpoint_source.resolve_checkpoint_path(
            {"TDF_CHECKPOINT_PATH": "missing.pt"},
            tmp_path,
        )


def test_checkpoint_download_requires_https_and_checksum():
    with pytest.raises(checkpoint_source.CheckpointSourceError, match="HTTPS"):
        checkpoint_source.resolve_checkpoint_path(
            {
                "TDF_CHECKPOINT_URL": "http://models.example/checkpoint",
                "TDF_CHECKPOINT_SHA256": "a" * 64,
            }
        )

    with pytest.raises(checkpoint_source.CheckpointSourceError, match="Configure both"):
        checkpoint_source.resolve_checkpoint_path(
            {"TDF_CHECKPOINT_URL": "https://models.example/checkpoint"}
        )


def test_private_checkpoint_download_is_hashed_cached_and_reused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    content = b"validated checkpoint bytes"
    cache_dir = tmp_path / "checkpoint-cache"
    calls: list[Request] = []

    def fake_open_request(request: Request) -> FakeResponse:
        calls.append(request)
        return FakeResponse(content)

    monkeypatch.setattr(checkpoint_source, "CHECKPOINT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(checkpoint_source, "_open_https_request", fake_open_request)
    settings = _settings(content)

    first_path = checkpoint_source.resolve_checkpoint_path(settings)
    second_path = checkpoint_source.resolve_checkpoint_path(settings)

    assert first_path == second_path
    assert first_path is not None
    assert first_path.read_bytes() == content
    assert len(calls) == 1
    assert calls[0].get_header("Authorization") == "Bearer secret-token"
    assert list(cache_dir.iterdir()) == [first_path]


def test_downloaded_checkpoint_must_match_configured_digest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cache_dir = tmp_path / "checkpoint-cache"
    monkeypatch.setattr(checkpoint_source, "CHECKPOINT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(
        checkpoint_source,
        "_open_https_request",
        lambda *_args, **_kwargs: FakeResponse(b"incorrect contents"),
    )
    settings = {
        "TDF_CHECKPOINT_URL": "https://models.example/checkpoint",
        "TDF_CHECKPOINT_SHA256": "0" * 64,
    }

    with pytest.raises(checkpoint_source.CheckpointSourceError, match="did not match"):
        checkpoint_source.resolve_checkpoint_path(settings)

    assert list(cache_dir.iterdir()) == []


def test_download_rejects_plain_http_redirect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    content = b"checkpoint"
    cache_dir = tmp_path / "checkpoint-cache"
    monkeypatch.setattr(checkpoint_source, "CHECKPOINT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(
        checkpoint_source,
        "_open_https_request",
        lambda *_args, **_kwargs: FakeResponse(
            content,
            final_url="http://models.example/checkpoint",
        ),
    )

    with pytest.raises(checkpoint_source.CheckpointSourceError, match="redirected"):
        checkpoint_source.resolve_checkpoint_path(_settings(content, token=""))

    assert list(cache_dir.iterdir()) == []


def test_https_redirect_does_not_forward_bearer_token_to_another_host():
    handler = checkpoint_source._HTTPSRedirectHandler()
    request = Request(
        "https://models.example/checkpoint",
        headers={"Authorization": "Bearer secret-token"},
    )

    redirected = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://storage.example/checkpoint",
    )

    assert redirected is not None
    assert redirected.get_header("Authorization") is None


def test_https_redirect_handler_rejects_downgrade():
    handler = checkpoint_source._HTTPSRedirectHandler()
    request = Request("https://models.example/checkpoint")

    redirected = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "http://models.example/checkpoint",
    )

    assert redirected is None
