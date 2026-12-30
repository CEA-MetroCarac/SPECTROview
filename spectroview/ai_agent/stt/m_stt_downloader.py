# spectroview/ai_agent/stt/m_stt_downloader.py
"""Streaming Hugging Face downloader with atomic writes and integrity validation.

This module performs no Qt imports and uses the project's centralized TLS
trust-store helper so corporate proxies and OS CA revocations are respected.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
from typing import Callable, Optional
import urllib.error
import urllib.request

from spectroview.ai_agent.stt.m_stt_models import (
    STTModelSpec,
    STTModelStatus,
    get_model_dir,
    validate_model_dir,
)
from spectroview.model.system.m_tls import build_ssl_context

log = logging.getLogger(__name__)

_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "SPECTROview-TinyASR-Downloader/1.0"

ProgressCallback = Callable[[int, int, str], None]


class DownloadCancelledError(RuntimeError):
    """Raised when a model download is cancelled by the user."""


class DownloadError(RuntimeError):
    """Raised when a model download fails or downloaded files fail validation."""


def _cleanup_part_files(model_dir: Path) -> None:
    if not model_dir.is_dir():
        return
    for part in model_dir.glob("*.part"):
        try:
            part.unlink()
        except OSError:
            pass


def _probe_content_length(url: str, ssl_ctx, timeout: float) -> int:
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout) as resp:
            raw = resp.headers.get("Content-Length")
            if raw and raw.isdigit():
                return int(raw)
    except Exception:
        pass
    return 0


def download_model(
    spec: STTModelSpec,
    stt_root: str | os.PathLike[str],
    *,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    force: bool = False,
    timeout: float = 30.0,
) -> STTModelStatus:
    """Download and validate the required INT4 runtime files for *spec*.

    Parameters
    ----------
    spec:
        Target TinyASR model specification.
    stt_root:
        Root ``stt_model/`` directory inside the SPECTROview working folder.
    progress_callback:
        Optional callback invoked as ``(bytes_done, total_bytes, filename)``.
    cancel_event:
        Optional ``threading.Event``; setting it aborts the download cleanly.
    force:
        When ``True``, re-download even if a valid installation already exists.
    timeout:
        Per-request socket timeout in seconds.
    """
    if not stt_root:
        raise DownloadError("STT model storage directory is not configured.")

    root_path = Path(stt_root)
    root_path.mkdir(parents=True, exist_ok=True)

    # Skip re-downloading if already complete and valid.
    if not force:
        existing = validate_model_dir(spec, root_path)
        if existing.valid:
            if progress_callback is not None:
                total = max(1, existing.installed_bytes)
                progress_callback(total, total, "")
            return existing

    model_dir = Path(get_model_dir(root_path, spec))
    model_dir.mkdir(parents=True, exist_ok=True)

    ssl_ctx = None
    try:
        ssl_ctx = build_ssl_context(strict_certifi=True)
    except Exception as exc:
        raise DownloadError(f"TLS configuration error: {exc}") from exc

    existing_status = validate_model_dir(spec, root_path)
    if force:
        files_to_fetch = list(spec.files)
    else:
        bad_names = set(existing_status.missing_files) | set(existing_status.corrupted_files)
        files_to_fetch = [f for f in spec.files if f.filename in bad_names]
        if not files_to_fetch:
            files_to_fetch = list(spec.files)

    # Estimate total bytes using HEAD when available, falling back to approx_size_mb.
    expected_total = 0
    for fspec in files_to_fetch:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled.")
        expected_total += _probe_content_length(spec.file_url(fspec.filename), ssl_ctx, timeout)
    if expected_total <= 0:
        expected_total = max(1, int(spec.approx_size_mb * 1024 * 1024))

    bytes_done = 0
    try:
        for fspec in files_to_fetch:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")

            url = spec.file_url(fspec.filename)
            dest = model_dir / fspec.filename
            part = model_dir / f"{fspec.filename}.part"

            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            try:
                with urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout) as resp:
                    status_code = getattr(resp, "status", 200)
                    if status_code and int(status_code) >= 400:
                        raise DownloadError(
                            f"HTTP {status_code} while downloading {fspec.filename}."
                        )
                    header_len = resp.headers.get("Content-Length") if resp.headers else None
                    if header_len and header_len.isdigit():
                        file_total = int(header_len)
                        if bytes_done + file_total > expected_total:
                            expected_total = bytes_done + file_total

                    with part.open("wb") as out_fh:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise DownloadCancelledError("Download cancelled.")
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            bytes_done += len(chunk)
                            if progress_callback is not None:
                                progress_callback(bytes_done, max(bytes_done, expected_total), fspec.filename)
            except DownloadCancelledError:
                raise
            except DownloadError:
                raise
            except urllib.error.HTTPError as exc:
                raise DownloadError(
                    f"HTTP error {exc.code} while downloading {fspec.filename}: {exc.reason}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise DownloadError(
                    f"Network error while downloading {fspec.filename}: {exc}"
                ) from exc

            # Atomic promote once file finished streaming cleanly.
            os.replace(part, dest)

    except DownloadCancelledError:
        _cleanup_part_files(model_dir)
        raise
    except Exception:
        _cleanup_part_files(model_dir)
        raise

    final_status = validate_model_dir(spec, root_path)
    if not final_status.valid:
        problems = []
        if final_status.missing_files:
            problems.append(f"missing: {', '.join(final_status.missing_files)}")
        if final_status.corrupted_files:
            problems.append(f"invalid: {', '.join(final_status.corrupted_files)}")
        raise DownloadError(
            f"Downloaded TinyASR model '{spec.model_id}' failed validation ({'; '.join(problems)})."
        )

    if progress_callback is not None:
        total = max(1, final_status.installed_bytes)
        progress_callback(total, total, "")

    return final_status
