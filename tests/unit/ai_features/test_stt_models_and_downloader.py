"""Unit tests for TinyASR model registry, validation, and atomic downloader."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import urllib.error

import pytest

from spectroview.ai_features.stt.m_stt_downloader import (
    DownloadCancelledError,
    DownloadError,
    download_model,
)
from spectroview.ai_features.stt.m_stt_models import (
    SUPPORTED_STT_MODELS,
    delete_model_dir,
    get_model_dir,
    get_model_spec,
    get_model_spec_by_id,
    list_model_statuses,
    normalize_stt_language,
    validate_model_dir,
)


def _write_valid_pack(stt_root: Path, lang_code: str = "en") -> Path:
    spec = get_model_spec(lang_code)
    model_dir = Path(get_model_dir(stt_root, spec))
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "tinyasr",
        "language_slots": {lang: i for i, lang in enumerate(spec.pack_languages)},
        "shared_vocab_size": 32,
        "language_vocab_size": 1024,
        "context_size": 2,
        "blank_idx": 0,
        "eou_idx": 12,
        "max_tokens_per_step": 5,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "tokens.json").write_text(json.dumps(["<blk>", "▁hello"] * 100), encoding="utf-8")
    for fspec in spec.files:
        if fspec.filename.endswith(".onnx"):
            (model_dir / fspec.filename).write_bytes(b"\x08\x09" + b"\x00" * fspec.expected_min_bytes)
    return model_dir


class _FakeResponse:
    def __init__(self, data: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestModelRegistryAndValidation:
    def test_supported_languages_include_en_and_fr(self):
        codes = {m.lang_code for m in SUPPORTED_STT_MODELS}
        assert {"en", "fr"} <= codes
        assert get_model_spec("en").model_id == "en-ru-uk"
        assert get_model_spec("fr").model_id == "fr-de"
        assert get_model_spec_by_id("fr-de").lang_code == "fr"
        assert (
            get_model_spec("en").huggingface_url
            == "https://huggingface.co/istupakov/tinyasr-onnx/tree/main/en-ru-uk"
        )
        assert (
            get_model_spec("fr").huggingface_url
            == "https://huggingface.co/istupakov/tinyasr-onnx/tree/main/fr-de"
        )

    def test_normalize_stt_language(self):
        assert normalize_stt_language("en") == "en"
        assert normalize_stt_language("en-US") == "en"
        assert normalize_stt_language("fr_FR") == "fr"
        assert normalize_stt_language("unknown") == "en"
        assert normalize_stt_language(None) == "en"

    def test_unknown_language_raises_key_error(self):
        with pytest.raises(KeyError):
            get_model_spec("zz")

    def test_missing_directory_reports_not_installed(self, tmp_path):
        status = validate_model_dir(get_model_spec("en"), tmp_path)
        assert status.installed is False
        assert status.valid is False
        assert len(status.missing_files) == 5

    def test_valid_pack_detected_and_listed(self, tmp_path):
        _write_valid_pack(tmp_path, "en")
        statuses = {s.spec.lang_code: s for s in list_model_statuses(tmp_path)}
        assert statuses["en"].installed is True
        assert statuses["en"].valid is True
        assert statuses["en"].missing_files == ()
        assert statuses["en"].corrupted_files == ()
        assert statuses["fr"].installed is False
        assert statuses["fr"].valid is False

    def test_rejects_git_lfs_pointer_and_html_and_bad_json(self, tmp_path):
        spec = get_model_spec("en")
        model_dir = _write_valid_pack(tmp_path, "en")
        (model_dir / "encoder.int4.onnx").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\n" + b"0" * (1024 * 1024)
        )
        (model_dir / "decoder.int4.onnx").write_bytes(
            b"<!DOCTYPE html><html>error</html>" + b" " * (100 * 1024)
        )
        (model_dir / "config.json").write_text("{bad json", encoding="utf-8")

        status = validate_model_dir(spec, tmp_path)
        assert status.valid is False
        assert "encoder.int4.onnx" in status.corrupted_files
        assert "decoder.int4.onnx" in status.corrupted_files
        assert "config.json" in status.corrupted_files

    def test_delete_model_dir_removes_pack(self, tmp_path):
        spec = get_model_spec("fr")
        model_dir = _write_valid_pack(tmp_path, "fr")
        assert delete_model_dir(spec, tmp_path) is True
        assert not model_dir.exists()
        assert delete_model_dir(spec, tmp_path) is False


class TestModelDownloader:
    def _build_payloads(self, spec) -> dict[str, bytes]:
        cfg = {
            "model_type": "tinyasr",
            "language_slots": {lang: i for i, lang in enumerate(spec.pack_languages)},
            "shared_vocab_size": 32,
            "language_vocab_size": 1024,
            "context_size": 2,
            "blank_idx": 0,
        }
        payloads = {
            "config.json": json.dumps(cfg).encode("utf-8"),
            "tokens.json": json.dumps(["<blk>", "▁ok"] * 100).encode("utf-8"),
        }
        for fspec in spec.files:
            if fspec.filename.endswith(".onnx"):
                payloads[fspec.filename] = b"\x08\x09" + b"\x01" * fspec.expected_min_bytes
        return payloads

    def test_download_model_streams_validates_and_reports_progress(self, tmp_path, monkeypatch):
        spec = get_model_spec("en")
        payloads = self._build_payloads(spec)
        requested_urls: list[str] = []

        def fake_urlopen(req, context=None, timeout=15.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            assert getattr(req, "method", "GET") != "HEAD"
            requested_urls.append(url)
            fname = url.rsplit("/", 1)[-1]
            return _FakeResponse(payloads[fname])

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        monkeypatch.setattr("spectroview.ai_features.stt.m_stt_downloader.build_ssl_context", lambda **kw: None)

        progress_events: list[tuple[int, int, str]] = []
        status = download_model(
            spec,
            tmp_path,
            progress_callback=lambda d, t, f: progress_events.append((d, t, f)),
        )
        assert status.valid is True
        assert len(progress_events) > 0
        assert not list(Path(status.model_dir).glob("*.part"))
        assert (Path(status.model_dir) / "manifest.json").is_file()
        # Only the 5 required INT4 files are fetched (no fp32/fp16/int8 weights)
        fetched_files = {u.rsplit("/", 1)[-1] for u in requested_urls}
        assert fetched_files == {f.filename for f in spec.files}
        # Manifest size mismatch is caught by validate_model_dir
        manifest_path = Path(status.model_dir) / "manifest.json"
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        mdata["files"]["encoder.int4.onnx"] += 1234
        manifest_path.write_text(json.dumps(mdata), encoding="utf-8")
        assert validate_model_dir(spec, tmp_path).valid is False
        assert "encoder.int4.onnx" in validate_model_dir(spec, tmp_path).corrupted_files

    def test_premature_eof_content_length_mismatch_rejected(self, tmp_path, monkeypatch):
        spec = get_model_spec("fr")
        payloads = self._build_payloads(spec)

        class _TruncatedResponse(_FakeResponse):
            def __init__(self, data: bytes, advertised_len: int) -> None:
                super().__init__(data)
                self.headers = {"Content-Length": str(advertised_len)}

        def fake_urlopen(req, context=None, timeout=15.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            fname = url.rsplit("/", 1)[-1]
            data = payloads[fname]
            if fname == "encoder.int4.onnx":
                return _TruncatedResponse(data, len(data) + 4096)
            return _FakeResponse(data)

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        monkeypatch.setattr("spectroview.ai_features.stt.m_stt_downloader.build_ssl_context", lambda **kw: None)

        with pytest.raises(DownloadError, match="Incomplete download"):
            download_model(spec, tmp_path)

        model_dir = Path(get_model_dir(tmp_path, spec))
        assert not (model_dir / "encoder.int4.onnx").exists()
        assert not list(model_dir.glob("*.part"))

    def test_skip_redownload_when_already_valid(self, tmp_path, monkeypatch):
        _write_valid_pack(tmp_path, "en")
        spec = get_model_spec("en")

        def fail_urlopen(*args, **kwargs):
            raise AssertionError("Should not touch network when model is already valid!")

        monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
        status = download_model(spec, tmp_path)
        assert status.valid is True

    def test_cancellation_cleans_up_part_files(self, tmp_path, monkeypatch):
        spec = get_model_spec("fr")
        payloads = self._build_payloads(spec)
        cancel_ev = threading.Event()

        def fake_urlopen(req, context=None, timeout=30.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            fname = url.rsplit("/", 1)[-1]
            if fname.endswith(".onnx"):
                cancel_ev.set()
            return _FakeResponse(payloads[fname])

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        monkeypatch.setattr("spectroview.ai_features.stt.m_stt_downloader.build_ssl_context", lambda **kw: None)

        with pytest.raises(DownloadCancelledError):
            download_model(spec, tmp_path, cancel_event=cancel_ev)

        model_dir = Path(get_model_dir(tmp_path, spec))
        assert not list(model_dir.glob("*.part"))

    def test_network_error_raises_download_error_and_cleans_up(self, tmp_path, monkeypatch):
        spec = get_model_spec("fr")

        def fake_urlopen(req, context=None, timeout=30.0):
            if getattr(req, "method", "GET") == "HEAD":
                return _FakeResponse(b"")
            raise urllib.error.URLError("offline")

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        monkeypatch.setattr("spectroview.ai_features.stt.m_stt_downloader.build_ssl_context", lambda **kw: None)

        with pytest.raises(DownloadError, match="Network error"):
            download_model(spec, tmp_path)

        model_dir = Path(get_model_dir(tmp_path, spec))
        assert not list(model_dir.glob("*.part"))
