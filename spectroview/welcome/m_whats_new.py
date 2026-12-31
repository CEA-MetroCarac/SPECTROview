# spectroview/welcome/m_whats_new.py
"""Pure Model: versioned What's New release notes schema and JSON repository."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from spectroview import resource_path
from spectroview.model.system.m_update_manager import parse_semver

log = logging.getLogger(__name__)

_DEFAULT_MANIFEST_REL = "spectroview/resources/welcome/releases.json"
_DEFAULT_IMAGES_REL = "spectroview/resources/welcome/images"


def _normalize_version_str(version: str) -> str:
    return str(version or "").strip().lstrip("vV")


def localize_text(value: Any, lang: str = "en") -> str:
    """Resolve a localized string from a ``{lang: text}`` mapping or plain string.

    Lookup order: requested ``lang`` → ``"en"`` → first non-empty string value.
    """
    if isinstance(value, str):
        return value
    if not isinstance(value, Mapping):
        return ""
    norm_lang = str(lang or "en").strip().lower().split("_", 1)[0].split("-", 1)[0]
    for candidate in (norm_lang, "en"):
        raw = value.get(candidate)
        if isinstance(raw, str) and raw.strip():
            return raw
    for raw in value.values():
        if isinstance(raw, str) and raw.strip():
            return raw
    return ""


def localize_list(value: Any, lang: str = "en") -> list[str]:
    """Resolve a localized list of strings from a mapping or plain sequence."""
    if isinstance(value, Mapping):
        norm_lang = str(lang or "en").strip().lower().split("_", 1)[0].split("-", 1)[0]
        raw_list = value.get(norm_lang) or value.get("en")
        if not raw_list:
            for candidate in value.values():
                if isinstance(candidate, (list, tuple)) and candidate:
                    raw_list = candidate
                    break
        if isinstance(raw_list, (list, tuple)):
            return [str(item) for item in raw_list if str(item).strip()]
        return []
    if isinstance(value, (list, tuple)):
        return [
            resolved
            for item in value
            if (resolved := localize_text(item, lang)).strip()
        ]
    return []


def resolve_welcome_image(
    image_name: str,
    images_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Safely resolve a bundled preview image inside the welcome images directory."""
    clean = str(image_name or "").strip()
    if not clean:
        return None
    base_dir = (
        Path(images_dir)
        if images_dir is not None
        else Path(resource_path(_DEFAULT_IMAGES_REL))
    ).resolve()
    candidate = (base_dir / clean).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        log.warning("Blocked unsafe welcome image path: %r", image_name)
        return None
    return candidate if candidate.is_file() else None


@dataclass(frozen=True)
class HighlightAction:
    """Optional interactive deep-link button attached to a highlight card."""

    type: str
    target: str
    label: dict[str, str] = field(default_factory=dict)

    def localized_label(self, lang: str = "en") -> str:
        return localize_text(self.label, lang)

    def to_payload(self, lang: str = "en") -> dict[str, str]:
        return {
            "type": self.type,
            "target": self.target,
            "label": self.localized_label(lang),
        }


@dataclass(frozen=True)
class HighlightItem:
    """One spotlight feature card inside a release's What's New view."""

    id: str
    category: str
    title: dict[str, str] = field(default_factory=dict)
    summary: dict[str, str] = field(default_factory=dict)
    benefits: list[dict[str, str]] = field(default_factory=list)
    image: str = ""
    icon: str = "sparkles"
    action: Optional[HighlightAction] = None

    def localized_title(self, lang: str = "en") -> str:
        return localize_text(self.title, lang)

    def localized_summary(self, lang: str = "en") -> str:
        return localize_text(self.summary, lang)

    def localized_benefits(self, lang: str = "en") -> list[str]:
        return [
            txt
            for entry in self.benefits
            if (txt := localize_text(entry, lang)).strip()
        ]


@dataclass(frozen=True)
class ReleaseNotes:
    """Structured release highlights for a single SPECTROview version."""

    version: str
    release_date: str = ""
    headline: dict[str, str] = field(default_factory=dict)
    summary: dict[str, str] = field(default_factory=dict)
    highlights: tuple[HighlightItem, ...] = field(default_factory=tuple)
    improvements: tuple[dict[str, str], ...] = field(default_factory=tuple)
    changelog_url: str = ""

    def localized_headline(self, lang: str = "en") -> str:
        return localize_text(self.headline, lang)

    def localized_summary(self, lang: str = "en") -> str:
        return localize_text(self.summary, lang)

    def localized_improvements(self, lang: str = "en") -> list[str]:
        return [
            txt
            for entry in self.improvements
            if (txt := localize_text(entry, lang)).strip()
        ]


def _coerce_lang_map(raw: Any) -> dict[str, str]:
    if isinstance(raw, str):
        return {"en": raw}
    if isinstance(raw, Mapping):
        return {
            str(k).strip().lower(): str(v)
            for k, v in raw.items()
            if isinstance(v, str)
        }
    return {}


def _parse_action(raw: Any) -> Optional[HighlightAction]:
    if not isinstance(raw, Mapping):
        return None
    action_type = str(raw.get("type", "") or "").strip().lower()
    target = str(raw.get("target", "") or "").strip()
    if not action_type or not target:
        return None
    return HighlightAction(
        type=action_type,
        target=target,
        label=_coerce_lang_map(raw.get("label")),
    )


def _parse_highlight(raw: Any) -> Optional[HighlightItem]:
    if not isinstance(raw, Mapping):
        return None
    item_id = str(raw.get("id", "") or "").strip()
    title = _coerce_lang_map(raw.get("title"))
    if not item_id or not title:
        return None
    benefits_raw = raw.get("benefits")
    benefits: list[dict[str, str]] = []
    if isinstance(benefits_raw, list):
        for entry in benefits_raw:
            mapped = _coerce_lang_map(entry)
            if mapped:
                benefits.append(mapped)
    return HighlightItem(
        id=item_id,
        category=str(raw.get("category", "new") or "new").strip().lower(),
        title=title,
        summary=_coerce_lang_map(raw.get("summary")),
        benefits=benefits,
        image=str(raw.get("image", "") or "").strip(),
        icon=str(raw.get("icon", "sparkles") or "sparkles").strip(),
        action=_parse_action(raw.get("action")),
    )


def _parse_release(raw: Any) -> Optional[ReleaseNotes]:
    if not isinstance(raw, Mapping):
        return None
    version = _normalize_version_str(str(raw.get("version", "") or ""))
    if not version:
        return None
    highlights: list[HighlightItem] = []
    for entry in raw.get("highlights", []) or []:
        item = _parse_highlight(entry)
        if item is not None:
            highlights.append(item)
    improvements: list[dict[str, str]] = []
    for entry in raw.get("improvements", []) or []:
        mapped = _coerce_lang_map(entry)
        if mapped:
            improvements.append(mapped)
    return ReleaseNotes(
        version=version,
        release_date=str(raw.get("release_date", "") or "").strip(),
        headline=_coerce_lang_map(raw.get("headline")),
        summary=_coerce_lang_map(raw.get("summary")),
        highlights=tuple(highlights),
        improvements=tuple(improvements),
        changelog_url=str(raw.get("changelog_url", "") or "").strip(),
    )


class WhatsNewRepository:
    """Loads and resolves versioned release notes from ``releases.json``."""

    def __init__(
        self,
        manifest_path: Optional[Path] = None,
        images_dir: Optional[Path] = None,
    ) -> None:
        self._manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else Path(resource_path(_DEFAULT_MANIFEST_REL))
        )
        self._images_dir = (
            Path(images_dir)
            if images_dir is not None
            else Path(resource_path(_DEFAULT_IMAGES_REL))
        )
        self._releases: list[ReleaseNotes] = self._load_releases()

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    @property
    def images_dir(self) -> Path:
        return self._images_dir

    def _load_releases(self) -> list[ReleaseNotes]:
        if not self._manifest_path.is_file():
            log.debug("What's New manifest not found at %s", self._manifest_path)
            return []
        try:
            payload = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            log.warning("Failed to parse What's New manifest %s: %s", self._manifest_path, exc)
            return []
        raw_releases = payload.get("releases") if isinstance(payload, Mapping) else None
        if not isinstance(raw_releases, list):
            return []
        releases: list[ReleaseNotes] = []
        for entry in raw_releases:
            parsed = _parse_release(entry)
            if parsed is not None:
                releases.append(parsed)
        releases.sort(key=lambda r: parse_semver(r.version), reverse=True)
        return releases

    def list_releases(self) -> list[ReleaseNotes]:
        """Return all available releases sorted newest-first."""
        return list(self._releases)

    def get_release(self, version: str) -> Optional[ReleaseNotes]:
        """Return exact matching release notes for *version*, or ``None``."""
        target = _normalize_version_str(version)
        if not target:
            return None
        for release in self._releases:
            if release.version == target:
                return release
        return None

    def resolve_release_for_version(self, current_version: str) -> Optional[ReleaseNotes]:
        """Resolve the most relevant release notes for *current_version*.

        Resolution priority:
        1. Exact normalized version match (stripping leading ``v``).
        2. Highest release in the same ``(major, minor)`` line with ``semver <= current``.
        3. Highest release overall with ``semver <= current`` (multi-version jump).
        """
        if not self._releases:
            return None
        norm_current = _normalize_version_str(current_version)
        exact = self.get_release(norm_current)
        if exact is not None:
            return exact

        curr_key = parse_semver(norm_current)
        curr_maj_min = curr_key[0][:2]

        eligible = [r for r in self._releases if parse_semver(r.version) <= curr_key]
        if not eligible:
            return None

        same_minor = [r for r in eligible if parse_semver(r.version)[0][:2] == curr_maj_min]
        if same_minor:
            return same_minor[0]
        return eligible[0]

    def resolve_image(self, image_name: str) -> Optional[Path]:
        """Resolve a preview image path belonging to this repository."""
        return resolve_welcome_image(image_name, images_dir=self._images_dir)
