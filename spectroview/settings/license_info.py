# spectroview/settings/license_info.py
"""License metadata and loader for bundled third-party notices.

Pure Python helper with no Qt or heavy third-party imports.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Optional

from spectroview import ICON_DIR

COPYRIGHT_NOTICE = "Copyright © 2024–2027 Van Hoan Le / CEA-MetroCarac"
LICENSE_SPDX = "GPL-3.0-or-later"
LICENSE_URL = "https://www.gnu.org/licenses/gpl-3.0.html"
REPO_LICENSE_URL = "https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"
THIRD_PARTY_FILENAME = "THIRD_PARTY_LICENSES.txt"
REPO_THIRD_PARTY_URL = (
    f"https://github.com/CEA-MetroCarac/SPECTROview/blob/main/{THIRD_PARTY_FILENAME}"
)


def find_third_party_notices_path() -> Optional[Path]:
    """Locate ``THIRD_PARTY_LICENSES.txt`` across frozen, dev, and wheel installs."""
    candidates = [
        Path(ICON_DIR).parent / THIRD_PARTY_FILENAME,
        Path(__file__).resolve().parents[2] / THIRD_PARTY_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    try:
        dist = importlib.metadata.distribution("spectroview")
        for rel in (f"licenses/{THIRD_PARTY_FILENAME}", THIRD_PARTY_FILENAME):
            located = dist.locate_file(rel)
            p = Path(str(located))
            if p.is_file():
                return p
    except Exception:
        pass

    return None


def load_third_party_notices() -> str:
    """Return the full text of ``THIRD_PARTY_LICENSES.txt`` or a concise fallback."""
    path = find_third_party_notices_path()
    if path is not None:
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            pass

    return (
        f"SPECTROview\n"
        f"{COPYRIGHT_NOTICE}\n"
        f"License: {LICENSE_SPDX} ({LICENSE_URL})\n\n"
        f"The accompanying {THIRD_PARTY_FILENAME} file could not be located.\n"
        f"See {REPO_LICENSE_URL} for full license details.\n"
    )
