"""Resolve the Phase 3 checkpoint from local configuration or a private artifact URL."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import os
from pathlib import Path
import re
import tempfile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_CACHE_DIR = Path(tempfile.gettempdir()) / "tomato-disease-framework" / "checkpoints"
MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


class CheckpointSourceError(RuntimeError):
    """Raised when a configured Phase 3 checkpoint cannot be safely resolved."""


class _HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Request,
        file_pointer: object,
        code: int,
        message: str,
        headers: object,
        new_url: str,
    ) -> Request | None:
        original_url = urlsplit(request.full_url)
        redirected_url = urlsplit(new_url)
        if redirected_url.scheme.lower() != "https":
            return None

        redirected_request = super().redirect_request(
            request,
            file_pointer,
            code,
            message,
            headers,
            new_url,
        )
        if redirected_request is not None and (
            original_url.scheme.lower(),
            original_url.hostname,
            original_url.port,
        ) != (
            redirected_url.scheme.lower(),
            redirected_url.hostname,
            redirected_url.port,
        ):
            redirected_request.remove_header("Authorization")
        return redirected_request


def _open_https_request(request: Request):
    return build_opener(_HTTPSRedirectHandler()).open(request, timeout=60)


def _configured_value(
    settings: Mapping[str, object],
    key: str,
) -> str:
    environment_value = os.environ.get(key)
    value = environment_value if environment_value is not None else settings.get(key, "")
    if not isinstance(value, str):
        raise CheckpointSourceError(f"{key} must be a string setting.")
    return value.strip()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _download_checkpoint(
    url: str,
    token: str,
    expected_sha256: str,
) -> Path:
    parsed_url = urlsplit(url)
    if (
        parsed_url.scheme.lower() != "https"
        or not parsed_url.netloc
        or parsed_url.username is not None
        or parsed_url.password is not None
    ):
        raise CheckpointSourceError("TDF_CHECKPOINT_URL must be an HTTPS URL.")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
        raise CheckpointSourceError(
            "TDF_CHECKPOINT_SHA256 must contain the checkpoint's 64-character SHA-256 digest."
        )

    normalized_digest = expected_sha256.lower()
    cache_path = CHECKPOINT_CACHE_DIR / f"phase3-{normalized_digest}.pt"
    if cache_path.is_file():
        if hmac.compare_digest(_sha256_file(cache_path), normalized_digest):
            return cache_path
        cache_path.unlink()

    CHECKPOINT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Tomato-Disease-Framework/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers, method="GET")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".phase3-checkpoint-",
            suffix=".tmp",
            dir=CHECKPOINT_CACHE_DIR,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            digest = hashlib.sha256()
            bytes_written = 0
            with _open_https_request(request) as response:
                final_url = urlsplit(response.geturl())
                if final_url.scheme.lower() != "https":
                    raise CheckpointSourceError(
                        "The checkpoint server redirected to an insecure URL."
                    )
                while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                    bytes_written += len(chunk)
                    if bytes_written > MAX_CHECKPOINT_BYTES:
                        raise CheckpointSourceError(
                            "The checkpoint exceeds the 512 MiB deployment limit."
                        )
                    digest.update(chunk)
                    temporary_file.write(chunk)

        if bytes_written == 0:
            raise CheckpointSourceError("The checkpoint artifact is empty.")
        if not hmac.compare_digest(digest.hexdigest(), normalized_digest):
            raise CheckpointSourceError(
                "The downloaded checkpoint did not match TDF_CHECKPOINT_SHA256."
            )
        temporary_path.replace(cache_path)
        return cache_path
    except CheckpointSourceError:
        raise
    except (OSError, URLError, TimeoutError, ValueError) as error:
        raise CheckpointSourceError(
            "The secure checkpoint download failed. Check the artifact URL and access settings."
        ) from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def resolve_checkpoint_path(
    settings: Mapping[str, object],
    project_root: str | Path = PROJECT_ROOT,
) -> Path | None:
    """Resolve an explicitly configured path or securely fetch a verified checkpoint."""
    root = Path(project_root).expanduser().resolve()
    configured_path = _configured_value(settings, "TDF_CHECKPOINT_PATH")
    if configured_path:
        checkpoint = Path(configured_path).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = root / checkpoint
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise CheckpointSourceError(
                "The configured TDF_CHECKPOINT_PATH is not available in this runtime."
            )
        return checkpoint

    url = _configured_value(settings, "TDF_CHECKPOINT_URL")
    token = _configured_value(settings, "TDF_CHECKPOINT_TOKEN")
    expected_sha256 = _configured_value(settings, "TDF_CHECKPOINT_SHA256")
    if not url and not token and not expected_sha256:
        return None
    if not url or not expected_sha256:
        raise CheckpointSourceError(
            "Configure both TDF_CHECKPOINT_URL and TDF_CHECKPOINT_SHA256 to use an external checkpoint."
        )
    return _download_checkpoint(url, token, expected_sha256)
