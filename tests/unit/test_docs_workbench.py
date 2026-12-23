"""Validation tests for the interactive SPECTROview MkDocs homepage workbench."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
MKDOCS_YML = REPO_ROOT / "mkdocs.yml"
DATA_JSON = DOCS_DIR / "assets" / "home" / "workbench_data.json"
PARTIAL_HTML = DOCS_DIR / "overrides" / "partials" / "home_workbench.html"
WORKBENCH_CSS = DOCS_DIR / "stylesheets" / "workbench.css"
WORKBENCH_JS = DOCS_DIR / "javascripts" / "workbench.js"


class _MkDocsYamlLoader(yaml.SafeLoader):
    pass


_MkDocsYamlLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda loader, suffix, node: f"python/name:{suffix}",
)


def _extract_wb_i18n_keys(html_text: str) -> dict[str, set[str]]:
    """Parse locale keys from Jinja wb_i18n dictionary in home_workbench.html."""
    block_match = re.search(r"\{%\s*set\s+wb_i18n\s*=\s*\{(.*?)\}\s*%\}", html_text, re.S)
    assert block_match, "wb_i18n dictionary not found in home_workbench.html"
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


def test_workbench_assets_and_mkdocs_registration():
    assert DATA_JSON.is_file(), "Missing docs/assets/home/workbench_data.json"
    assert PARTIAL_HTML.is_file(), "Missing home_workbench.html partial"
    assert WORKBENCH_CSS.is_file(), "Missing docs/stylesheets/workbench.css"
    assert WORKBENCH_JS.is_file(), "Missing docs/javascripts/workbench.js"

    with MKDOCS_YML.open("r", encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=_MkDocsYamlLoader)
    assert "stylesheets/workbench.css" in cfg.get("extra_css", [])
    assert "javascripts/workbench.js" in cfg.get("extra_javascript", [])


def test_workbench_data_schema_finiteness_and_budget():
    raw = DATA_JSON.read_bytes()
    size_kb = len(raw) / 1024.0
    assert size_kb < 135.0, f"workbench_data.json too large: {size_kb:.1f} KB"

    data = json.loads(raw.decode("utf-8"))
    assert set(data["spectra"].keys()) == {"graphene", "mos2_si", "ingan_pl"}
    assert set(data["maps"].keys()) == {"mos2_map", "si_wafer"}
    assert set(data["graphs"].keys()) == {"wafer_lot", "stress_cal", "mos2_layers"}

    for key, spec in data["spectra"].items():
        x = np.asarray(spec["x"], dtype=float)
        assert x.size >= 150
        assert np.all(np.isfinite(x))
        assert len(spec["names"]) == len(spec["series"])
        for row in spec["series"]:
            arr = np.asarray(row, dtype=float)
            assert arr.size == x.size
            assert np.all(np.isfinite(arr))
        assert len(spec["peaks"]) >= 1

    pca = data["spectra"]["ingan_pl"]["pca"]
    assert len(pca["var_pct"]) == 5
    assert len(pca["loadings"]) == 2
    assert len(pca["scores"]) == len(data["spectra"]["ingan_pl"]["series"])

    for key, mp in data["maps"].items():
        n_pts = mp["n_pts"]
        n_wn = len(mp["wn"])
        blob = base64.b64decode(mp["b64"])
        itemsize = 2 if mp["dtype"] == "u16" else 1
        assert len(blob) == n_pts * n_wn * itemsize, f"Tensor size mismatch for {key}"
        assert len(mp["x"]) == n_pts and len(mp["y"]) == n_pts
        for metric in mp["metrics"].values():
            vals = np.asarray(metric["values"], dtype=float)
            assert vals.size == n_pts
            assert np.all(np.isfinite(vals))

    lot = data["graphs"]["wafer_lot"]
    assert len(lot["rows"]) == 98
    assert all(len(r) == len(lot["columns"]) for r in lot["rows"])


def test_workbench_i18n_five_locale_key_parity():
    html = PARTIAL_HTML.read_text(encoding="utf-8")
    locales = _extract_wb_i18n_keys(html)
    assert set(locales.keys()) == {"en", "fr", "de", "ru", "zh"}
    base_keys = locales["en"]
    assert len(base_keys) >= 90
    for loc in ("fr", "de", "ru", "zh"):
        missing = sorted(base_keys - locales[loc])
        extra = sorted(locales[loc] - base_keys)
        assert not missing, f"Missing keys in wb_i18n[{loc}]: {missing}"
        assert not extra, f"Extra keys in wb_i18n[{loc}]: {extra}"


def test_workbench_embedded_in_all_built_locales(tmp_path):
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

    expected_src = {
        site_dir / "index.html": 'data-wb-src="assets/home/workbench_data.json"',
        site_dir / "fr" / "index.html": 'data-wb-src="../assets/home/workbench_data.json"',
        site_dir / "de" / "index.html": 'data-wb-src="../assets/home/workbench_data.json"',
        site_dir / "ru" / "index.html": 'data-wb-src="../assets/home/workbench_data.json"',
        site_dir / "zh" / "index.html": 'data-wb-src="../assets/home/workbench_data.json"',
    }
    assert (site_dir / "assets" / "home" / "workbench_data.json").is_file()
    for page_path, src_attr in expected_src.items():
        html = page_path.read_text(encoding="utf-8")
        assert 'id="sv-workbench"' in html, f"Missing #sv-workbench in {page_path}"
        assert src_attr in html, f"Wrong data-wb-src in {page_path}"
        assert 'id="sv-wb-i18n"' in html, f"Missing #sv-wb-i18n in {page_path}"
