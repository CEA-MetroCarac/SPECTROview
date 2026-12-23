"""Validation tests for the DeepSeek-inspired SPECTROview MkDocs homepage."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
MKDOCS_YML = REPO_ROOT / "mkdocs.yml"
HERO_HTML = DOCS_DIR / "overrides" / "partials" / "home_hero.html"
MAIN_HTML = DOCS_DIR / "overrides" / "main.html"
HOME_CSS = DOCS_DIR / "stylesheets" / "home.css"
HOME_JS = DOCS_DIR / "javascripts" / "home.js"
HOME_ASSETS = DOCS_DIR / "assets" / "home"


class _MkDocsYamlLoader(yaml.SafeLoader):
    pass


_MkDocsYamlLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda loader, suffix, node: f"python/name:{suffix}",
)


def _extract_hero_i18n_keys(html_text: str) -> dict[str, set[str]]:
    block_match = re.search(r"\{%\s*set\s+hero_i18n\s*=\s*\{(.*?)\}\s*%\}", html_text, re.S)
    assert block_match, "hero_i18n dictionary not found in home_hero.html"
    body = block_match.group(1)
    locales: dict[str, set[str]] = {}
    current: str | None = None
    for line in body.splitlines():
        m_loc = re.match(r"^\s*'(en|fr|de|ru|zh)':\s*\{\s*$", line)
        if m_loc:
            current = m_loc.group(1)
            locales[current] = set()
            continue
        if current and re.match(r"^\s*\},\s*$", line):
            current = None
            continue
        if current:
            m_key = re.match(r"^\s*'([a-z0-9_]+)':", line)
            if m_key:
                locales[current].add(m_key.group(1))
    return locales


def test_workbench_artifacts_removed():
    removed = [
        DOCS_DIR / "overrides" / "partials" / "home_workbench.html",
        DOCS_DIR / "stylesheets" / "workbench.css",
        DOCS_DIR / "javascripts" / "workbench.js",
        HOME_ASSETS / "workbench_data.json",
        REPO_ROOT / "tests" / "unit" / "test_docs_workbench.py",
    ]
    for path in removed:
        assert not path.exists(), f"Workbench artifact should be removed: {path}"

    with MKDOCS_YML.open("r", encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=_MkDocsYamlLoader)
    assert "stylesheets/workbench.css" not in cfg.get("extra_css", [])
    assert "javascripts/workbench.js" not in cfg.get("extra_javascript", [])
    assert "stylesheets/home.css" in cfg.get("extra_css", [])
    assert "javascripts/home.js" in cfg.get("extra_javascript", [])

    main_html = MAIN_HTML.read_text(encoding="utf-8")
    assert "home_workbench.html" not in main_html
    assert "home_hero.html" in main_html


def test_homepage_assets_exist_and_within_budget():
    expected_pngs = [
        "icon_sm.png",
        "app_window_maps.png",
        "hero_spectra.png",
        "showcase_spectra_dark.png",
        "showcase_heatmap_3d_dark.png",
        "showcase_maps_wafer_dark.png",
        "showcase_rgb_live_dark.png",
        "showcase_trpl_dark.png",
        "showcase_graphs_dark.png",
        "showcase_fit_builder.png",
        "showcase_customize_graph.png",
        "mva_summary_dark.png",
    ]
    for name in expected_pngs:
        p = HOME_ASSETS / name
        assert p.is_file(), f"Missing homepage asset: {p}"
        size_kb = p.stat().st_size / 1024.0
        assert size_kb <= 350.0, f"Asset {name} exceeds 350 KB budget: {size_kb:.1f} KB"

    assert HOME_CSS.is_file()
    assert HOME_JS.is_file()


def test_hero_i18n_five_locale_key_parity():
    html = HERO_HTML.read_text(encoding="utf-8")
    locales = _extract_hero_i18n_keys(html)
    assert set(locales.keys()) == {"en", "fr", "de", "ru", "zh"}
    base = locales["en"]
    assert len(base) >= 20
    for loc in ("fr", "de", "ru", "zh"):
        missing = sorted(base - locales[loc])
        extra = sorted(locales[loc] - base)
        assert not missing, f"Missing keys in hero_i18n[{loc}]: {missing}"
        assert not extra, f"Extra keys in hero_i18n[{loc}]: {extra}"


def test_homepage_sections_built_across_all_locales(tmp_path):
    pytest.importorskip("mkdocs")
    pytest.importorskip("mkdocs_static_i18n")

    site_dir = tmp_path / "site"
    env = os.environ.copy()
    env["SPECTROVIEW_DOCS_NO_STAMP"] = "1"
    env["NO_MKDOCS_2_WARNING"] = "1"

    proc = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(site_dir)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    required_ids = [
        'id="sec-workspaces"',
        'id="sec-fitting"',
        'id="sec-ai"',
        'id="sec-dev"',
        'id="sec-docs"',
        'id="sec-ecosystem"',
    ]
    pages = [
        site_dir / "index.html",
        site_dir / "fr" / "index.html",
        site_dir / "de" / "index.html",
        site_dir / "ru" / "index.html",
        site_dir / "zh" / "index.html",
    ]
    for page_path in pages:
        html = page_path.read_text(encoding="utf-8")
        assert "sv-workbench" not in html, f"Stale workbench reference in {page_path}"
        assert "sv-hero-window" in html, f"Missing .sv-hero-window in {page_path}"
        assert "assets/home/app_window_maps.png" in html, f"Missing authentic app screenshot in {page_path}"
        for rid in required_ids:
            assert rid in html, f"Missing {rid} in {page_path}"
