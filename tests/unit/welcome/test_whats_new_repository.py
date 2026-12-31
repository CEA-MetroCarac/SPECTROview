"""Unit tests for What's New JSON repository, bundled assets, and MVVM boundaries."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from PySide6.QtGui import QImage

from spectroview import VERSION
from spectroview.welcome.m_whats_new import (
    WhatsNewRepository,
    localize_list,
    localize_text,
    resolve_welcome_image,
)

_EXPECTED_LANGS = ("en", "fr", "zh", "de", "ru")
_WELCOME_ROOT = Path(__file__).resolve().parents[3] / "spectroview" / "welcome"


class TestBundledReleaseNotes:
    def test_bundled_manifest_has_current_version_and_all_five_locales(self):
        repo = WhatsNewRepository()
        assert repo.manifest_path.is_file()
        rel = repo.get_release(VERSION)
        assert rel is not None, f"Missing release notes for current VERSION {VERSION}"

        for lang in _EXPECTED_LANGS:
            assert rel.headline.get(lang, "").strip(), f"Missing headline[{lang}]"
            assert rel.summary.get(lang, "").strip(), f"Missing summary[{lang}]"
            assert len(rel.highlights) >= 3
            for item in rel.highlights:
                assert item.title.get(lang, "").strip(), f"{item.id} missing title[{lang}]"
                assert item.summary.get(lang, "").strip(), f"{item.id} missing summary[{lang}]"
                for b in item.benefits:
                    assert b.get(lang, "").strip(), f"{item.id} missing benefit[{lang}]"
                if item.action is not None:
                    assert item.action.label.get(lang, "").strip(), f"{item.id} missing action.label[{lang}]"
            for imp in rel.improvements:
                assert imp.get(lang, "").strip(), f"Improvement missing [{lang}]"

    def test_bundled_images_exist_and_are_lightweight_valid_pngs(self):
        repo = WhatsNewRepository()
        images = sorted(repo.images_dir.glob("*.png"))
        assert len(images) >= 3
        for img_path in images:
            qimg = QImage(str(img_path))
            assert not qimg.isNull(), f"Invalid PNG: {img_path}"
            assert qimg.width() <= 800, f"Preview PNG exceeds 800px width: {img_path}"
            assert img_path.stat().st_size < 150 * 1024, f"Preview PNG too large: {img_path}"

        rel = repo.get_release(VERSION)
        assert rel is not None
        for item in rel.highlights:
            if item.image:
                resolved = repo.resolve_image(item.image)
                assert resolved is not None and resolved.is_file(), f"Missing {item.image}"

    def test_resolve_welcome_image_blocks_traversal(self, tmp_path):
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        outside = tmp_path / "secret.png"
        outside.write_bytes(b"PNG")
        assert resolve_welcome_image("../secret.png", images_dir=images_dir) is None
        assert resolve_welcome_image("", images_dir=images_dir) is None

    def test_missing_or_corrupt_manifest_degrades_gracefully(self, tmp_path):
        missing = WhatsNewRepository(manifest_path=tmp_path / "nope.json", images_dir=tmp_path)
        assert missing.list_releases() == []
        assert missing.resolve_release_for_version("27.1.1") is None

        corrupt_path = tmp_path / "bad.json"
        corrupt_path.write_text("{not valid json", encoding="utf-8")
        corrupt = WhatsNewRepository(manifest_path=corrupt_path, images_dir=tmp_path)
        assert corrupt.list_releases() == []

    def test_localize_helpers_fallback_order(self):
        mapping = {"en": "Hello", "fr": "Bonjour"}
        assert localize_text(mapping, "fr") == "Bonjour"
        assert localize_text(mapping, "de-DE") == "Hello"
        assert localize_text({"ru": "Привет"}, "zh") == "Привет"
        assert localize_text("Plain", "fr") == "Plain"
        assert localize_list({"en": ["A", "B"], "fr": ["X"]}, "fr") == ["X"]
        assert localize_list({"en": ["A", "B"]}, "de") == ["A", "B"]

    def test_resolve_release_prefers_exact_then_minor_then_latest_lower(self, tmp_path):
        manifest = tmp_path / "releases.json"
        manifest.write_text(
            json.dumps(
                {
                    "releases": [
                        {"version": "26.48.0", "headline": {"en": "Old"}},
                        {"version": "27.1.0", "headline": {"en": "Minor 27.1"}},
                        {"version": "28.0.0", "headline": {"en": "Future 28"}},
                    ]
                }
            ),
            encoding="utf-8",
        )
        repo = WhatsNewRepository(manifest_path=manifest, images_dir=tmp_path)
        assert repo.resolve_release_for_version("v27.1.0").version == "27.1.0"
        assert repo.resolve_release_for_version("27.1.5").version == "27.1.0"
        assert repo.resolve_release_for_version("27.4.0").version == "27.1.0"
        assert repo.resolve_release_for_version("25.0.0") is None


class TestWelcomeArchitectureBoundaries:
    def test_models_have_no_qt_widget_or_ui_imports(self):
        for name in ("m_welcome_state.py", "m_whats_new.py"):
            path = _WELCOME_ROOT / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("PySide6.QtWidgets")
                    assert not node.module.startswith("spectroview.view")
                    assert not node.module.startswith("spectroview.welcome.ui")

    def test_viewmodel_has_no_view_or_ui_imports(self):
        path = _WELCOME_ROOT / "vm_welcome.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("spectroview.view")
                assert not node.module.startswith("spectroview.welcome.ui")
                assert not node.module.startswith("PySide6.QtWidgets")

    def test_welcome_package_has_no_pep562_lazy_facade(self):
        for init_path in (_WELCOME_ROOT / "__init__.py", _WELCOME_ROOT / "ui" / "__init__.py"):
            assert "def __getattr__" not in init_path.read_text(encoding="utf-8")

    def test_no_top_level_heavy_imports(self):
        banned = {"scipy", "openai", "anthropic", "ollama", "mcp", "onnxruntime"}
        for py_file in sorted(_WELCOME_ROOT.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in banned
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in banned
