# spectroview/ai_features/stt/m_stt_models.py
"""Registry, path resolution, and integrity validation for local TinyASR models.

This module belongs strictly to the Model layer: it performs no Qt imports and
does not import ``onnxruntime`` or any audio backend.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from typing import Optional


@dataclass(frozen=True)
class STTFileSpec:
    """Metadata describing a single required runtime file inside a model pack."""

    filename: str
    expected_min_bytes: int = 1


@dataclass(frozen=True)
class STTModelSpec:
    """Definition of a supported TinyASR language model entry."""

    lang_code: str
    display_name: str
    native_name: str
    badge: str
    model_id: str
    pack_languages: tuple[str, ...]
    repo_id: str
    upstream_repo: str
    quantization: str
    approx_size_mb: float
    files: tuple[STTFileSpec, ...]

    def file_url(self, filename: str) -> str:
        """Return the direct Hugging Face resolve URL for *filename*."""
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{self.model_id}/{filename}"

    @property
    def huggingface_url(self) -> str:
        """Return the Hugging Face directory URL for this model pack."""
        return f"https://huggingface.co/{self.repo_id}/tree/main/{self.model_id}"


@dataclass(frozen=True)
class STTModelStatus:
    """On-disk installation and validation status for one :class:`STTModelSpec`."""

    spec: STTModelSpec
    model_dir: str
    installed: bool
    valid: bool
    missing_files: tuple[str, ...]
    corrupted_files: tuple[str, ...]
    installed_bytes: int


_INT4_REQUIRED_FILES: tuple[STTFileSpec, ...] = (
    STTFileSpec("config.json", expected_min_bytes=100),
    STTFileSpec("tokens.json", expected_min_bytes=500),
    STTFileSpec("encoder.int4.onnx", expected_min_bytes=1024 * 1024),
    STTFileSpec("decoder.int4.onnx", expected_min_bytes=100 * 1024),
    STTFileSpec("joiner.int4.onnx", expected_min_bytes=50 * 1024),
)

# Licensing / provenance audit note (2027-01-02):
# - TinyASR INT4 ONNX model packs are downloaded on demand by the user and are
#   never bundled into SPECTROview Python wheels or desktop installers.
# - ``istupakov/tinyasr-onnx`` currently declares ``GPL-3.0`` on its Hugging
#   Face model card (compatible with SPECTROview's ``GPL-3.0-or-later``),
#   whereas upstream ``TelegramMessenger/TinyASR`` (``dkaraush/tinyasr``) was
#   relicensed to ``Apache-2.0``.
# - If SPECTROview ever transitions away from GPL-3.0 or ships a commercial
#   edition, switch ``repo_id`` / download URLs to an explicitly Apache-2.0
#   ONNX export and verify clean-room provenance of ``m_tinyasr_engine.py`` and
#   ``m_audio_preprocess.py`` against upstream Apache-2.0 releases.
SUPPORTED_STT_MODELS: tuple[STTModelSpec, ...] = (
    STTModelSpec(
        lang_code="en",
        display_name="English",
        native_name="English",
        badge="EN",
        model_id="en-ru-uk",
        pack_languages=("en", "ru", "uk"),
        repo_id="istupakov/tinyasr-onnx",
        upstream_repo="TelegramMessenger/TinyASR",
        quantization="INT4",
        approx_size_mb=46.1,
        files=_INT4_REQUIRED_FILES,
    ),
    STTModelSpec(
        lang_code="fr",
        display_name="French",
        native_name="Français",
        badge="FR",
        model_id="fr-de",
        pack_languages=("fr", "de"),
        repo_id="istupakov/tinyasr-onnx",
        upstream_repo="TelegramMessenger/TinyASR",
        quantization="INT4",
        approx_size_mb=45.1,
        files=_INT4_REQUIRED_FILES,
    ),
)

DEFAULT_STT_LANGUAGE = "en"
_SPECS_BY_LANG: dict[str, STTModelSpec] = {m.lang_code: m for m in SUPPORTED_STT_MODELS}
_SPECS_BY_MODEL_ID: dict[str, STTModelSpec] = {m.model_id: m for m in SUPPORTED_STT_MODELS}


def normalize_stt_language(lang_code: Optional[str]) -> str:
    """Normalize a language code to a supported TinyASR language code."""
    raw = str(lang_code or "").strip().lower()
    if raw in _SPECS_BY_LANG:
        return raw
    prefix = raw.split("-")[0].split("_")[0]
    if prefix in _SPECS_BY_LANG:
        return prefix
    return DEFAULT_STT_LANGUAGE


def get_model_spec(lang_code: str) -> STTModelSpec:
    """Return the :class:`STTModelSpec` for *lang_code*, raising ``KeyError`` if unknown."""
    key = str(lang_code or "").strip().lower()
    if key not in _SPECS_BY_LANG:
        supported = ", ".join(sorted(_SPECS_BY_LANG))
        raise KeyError(f"Unsupported STT language '{lang_code}'. Supported: {supported}.")
    return _SPECS_BY_LANG[key]


def get_model_spec_by_id(model_id: str) -> STTModelSpec:
    """Return the :class:`STTModelSpec` matching *model_id*, raising ``KeyError`` if unknown."""
    key = str(model_id or "").strip()
    if key not in _SPECS_BY_MODEL_ID:
        raise KeyError(f"Unknown STT model id '{model_id}'.")
    return _SPECS_BY_MODEL_ID[key]


def _is_within_dir(target: Path, base: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def get_model_dir(stt_root: str | os.PathLike[str], spec: STTModelSpec) -> str:
    """Return the absolute path where *spec* is stored inside *stt_root*."""
    if not stt_root:
        return ""
    base = Path(stt_root).resolve()
    candidate = (base / spec.model_id).resolve()
    if not _is_within_dir(candidate, base):
        raise ValueError(f"Invalid model directory outside STT root: {spec.model_id}")
    return str(candidate)


def _looks_like_text_pointer_or_html(path: Path) -> bool:
    """Return ``True`` if a binary ONNX file starts with a Git LFS pointer or HTML error page."""
    try:
        with path.open("rb") as fh:
            head = fh.read(256)
    except OSError:
        return True
    if not head:
        return True
    lower = head.lstrip().lower()
    return (
        lower.startswith(b"version https://git-lfs")
        or lower.startswith(b"<!doctype")
        or lower.startswith(b"<html")
        or lower.startswith(b'{"error"')
    )


def _validate_config_json(path: Path, lang_code: str) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    slots = data.get("language_slots")
    if not isinstance(slots, dict) or lang_code not in slots:
        return False
    if "blank_idx" not in data:
        return False
    return True


def _validate_tokens_json(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, list) and len(data) > 0 and all(isinstance(t, str) for t in data)


MANIFEST_FILENAME = "manifest.json"


def _load_manifest_sizes(model_dir: Path) -> Optional[dict[str, int]]:
    manifest_path = model_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict):
        return None
    out: dict[str, int] = {}
    for name, size in files.items():
        if isinstance(name, str) and isinstance(size, int) and not isinstance(size, bool) and size >= 0:
            out[name] = size
    return out


def validate_model_dir(
    spec: STTModelSpec, stt_root: str | os.PathLike[str]
) -> STTModelStatus:
    """Inspect and validate all required files for *spec* under *stt_root*."""
    if not stt_root:
        return STTModelStatus(
            spec=spec,
            model_dir="",
            installed=False,
            valid=False,
            missing_files=tuple(f.filename for f in spec.files),
            corrupted_files=(),
            installed_bytes=0,
        )

    model_dir_str = get_model_dir(stt_root, spec)
    model_dir = Path(model_dir_str)
    if not model_dir.is_dir():
        return STTModelStatus(
            spec=spec,
            model_dir=model_dir_str,
            installed=False,
            valid=False,
            missing_files=tuple(f.filename for f in spec.files),
            corrupted_files=(),
            installed_bytes=0,
        )

    manifest_sizes = _load_manifest_sizes(model_dir)
    missing: list[str] = []
    corrupted: list[str] = []
    total_bytes = 0
    any_present = False

    for fspec in spec.files:
        fpath = model_dir / fspec.filename
        if not fpath.is_file():
            missing.append(fspec.filename)
            continue
        any_present = True
        try:
            size = fpath.stat().st_size
        except OSError:
            corrupted.append(fspec.filename)
            continue
        total_bytes += size
        if size < fspec.expected_min_bytes:
            corrupted.append(fspec.filename)
            continue
        if manifest_sizes is not None and fspec.filename in manifest_sizes:
            if size != manifest_sizes[fspec.filename]:
                corrupted.append(fspec.filename)
                continue
        if fspec.filename == "config.json":
            if not _validate_config_json(fpath, spec.lang_code):
                corrupted.append(fspec.filename)
        elif fspec.filename == "tokens.json":
            if not _validate_tokens_json(fpath):
                corrupted.append(fspec.filename)
        elif fspec.filename.endswith(".onnx"):
            if _looks_like_text_pointer_or_html(fpath):
                corrupted.append(fspec.filename)

    valid = (len(missing) == 0) and (len(corrupted) == 0)
    return STTModelStatus(
        spec=spec,
        model_dir=model_dir_str,
        installed=any_present,
        valid=valid,
        missing_files=tuple(missing),
        corrupted_files=tuple(corrupted),
        installed_bytes=total_bytes,
    )


def list_model_statuses(stt_root: str | os.PathLike[str]) -> list[STTModelStatus]:
    """Return validation status entries for all :data:`SUPPORTED_STT_MODELS`."""
    return [validate_model_dir(spec, stt_root) for spec in SUPPORTED_STT_MODELS]


def delete_model_dir(spec: STTModelSpec, stt_root: str | os.PathLike[str]) -> bool:
    """Safely remove the downloaded files for *spec* inside *stt_root*.

    Returns ``True`` if a directory was deleted, ``False`` if it did not exist.
    """
    if not stt_root:
        return False
    base = Path(stt_root).resolve()
    target = Path(get_model_dir(stt_root, spec))
    if not _is_within_dir(target, base) or target == base:
        raise ValueError(f"Refusing to delete unsafe path: {target}")
    if not target.exists():
        return False
    shutil.rmtree(target)
    return True
