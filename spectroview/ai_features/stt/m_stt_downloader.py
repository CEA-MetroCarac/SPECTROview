# spectroview/ai_features/stt/m_stt_downloader.py
"""Streaming Hugging Face downloader with atomic writes and integrity validation.

This module performs no Qt imports and uses the project's centralized TLS
trust-store helper so corporate proxies and OS CA revocations are respected.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable, Optional
import urllib.error
import urllib.request

from spectroview.ai_features.stt.m_stt_models import (
    MANIFEST_FILENAME,
    STTModelSpec,
    STTModelStatus,
    get_model_dir,
    validate_model_dir,
)
from spectroview.model.system.m_tls import build_ssl_context

log = logging.getLogger(__name__)

_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "SPECTROview-TinyASR-Downloader/1.0"
_PROGRESS_MIN_INTERVAL_SEC = 0.05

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


def _write_manifest(model_dir: Path, spec: STTModelSpec) -> None:
    sizes: dict[str, int] = {}
    for fspec in spec.files:
        fpath = model_dir / fspec.filename
        if fpath.is_file():
            sizes[fspec.filename] = int(fpath.stat().st_size)
    manifest_path = model_dir / MANIFEST_FILENAME
    part_path = model_dir / f"{MANIFEST_FILENAME}.part"
    part_path.write_text(json.dumps({"files": sizes}, indent=2), encoding="utf-8")
    os.replace(part_path, manifest_path)


def download_model(
    spec: STTModelSpec,
    stt_root: str | os.PathLike[str],
    *,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    force: bool = False,
    timeout: float = 15.0,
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

    # Estimate total bytes without blocking HEAD round-trips; refined dynamically from GET headers.
    expected_total = max(1, int(spec.approx_size_mb * 1024 * 1024))
    bytes_done = 0
    last_emit_pct = -1
    last_emit_time = 0.0
    file_sizes_seen: dict[str, int] = {}

    try:
        for fspec in files_to_fetch:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")

            url = spec.file_url(fspec.filename)
            dest = model_dir / fspec.filename
            part = model_dir / f"{fspec.filename}.part"

            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            file_total: Optional[int] = None
            file_written = 0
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
                            chunk_len = len(chunk)
                            file_written += chunk_len
                            bytes_done += chunk_len
                            if progress_callback is not None:
                                total_est = max(bytes_done, expected_total)
                                pct = int(min(100, (bytes_done * 100) // max(1, total_est)))
                                now = time.monotonic()
                                if (
                                    last_emit_pct < 0
                                    or pct != last_emit_pct
                                    or (now - last_emit_time) >= _PROGRESS_MIN_INTERVAL_SEC
                                ):
                                    last_emit_pct = pct
                                    last_emit_time = now
                                    progress_callback(bytes_done, total_est, fspec.filename)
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

            if file_total is not None and file_written != file_total:
                raise DownloadError(
                    f"Incomplete download for {fspec.filename}: received {file_written} of {file_total} bytes."
                )

            # Atomic promote only after full byte count verified.
            os.replace(part, dest)
            file_sizes_seen[fspec.filename] = file_written

    except DownloadCancelledError:
        _cleanup_part_files(model_dir)
        raise
    except Exception:
        _cleanup_part_files(model_dir)
        raise

    # Write manifest with exact byte sizes before final validation.
    try:
        _write_manifest(model_dir, spec)
    except OSError as exc:
        log.debug("Failed to write TinyASR manifest.json: %s", exc)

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
