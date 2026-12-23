"""m_skill_registry.py — Progressive-disclosure Skill discovery and routing.

Discovers modular SPECTROview skill packages under ``skills/`` — supporting
both a root skill (``skills/SKILL.md`` with ``skills/references/*.md`` and
``skills/scripts/*.py``) and sibling skill subdirectories
(``skills/<skill-name>/SKILL.md``) — caches parsed metadata by file mtime,
selects relevant skills for a user turn without extra LLM round-trips, and
renders compact MCP-aligned guidance for both the integrated AI Chat and
external MCP clients.

Pure Model layer: holds zero Qt widget references and imports no heavy SDKs.
"""
from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", re.DOTALL)
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_FENCED_SHELL_BLOCK_RE = re.compile(
    r"```(?:bash|sh|zsh|powershell|pwsh|cmd|console)[^\n]*\n.*?```",
    re.DOTALL | re.IGNORECASE,
)

#: Trivial single-action UI/graph queries that need zero extra domain skill text.
_TRIVIAL_TURN_RE = re.compile(
    r"^\s*(?:hi|hello|hey|bonjour|salut|thanks|thank you|merci|"
    r"(?:delete|close|remove|show|focus|undo|redo)\s+(?:all\s+)?graphs?(?:\s+#?\d+)?|"
    r"clear\s+(?:the\s+)?workspace)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

#: Sections inside SKILL.md targeted solely at offline CLI subprocess execution;
#: omitted in ``mode="mcp"`` so the in-app LLM uses native MCP tools directly.
_CLI_ONLY_HEADING_TOKENS = (
    "headless cli",
    "mode 2 — headless",
    "mode 2: headless",
    "offline cli",
    "cli script",
    "headless fallback",
)


@dataclass(frozen=True)
class SkillSpec:
    """Lightweight metadata for one discovered SPECTROview skill package."""

    name: str
    description: str
    skill_dir: Path
    triggers: Tuple[str, ...] = ()
    workspaces: Tuple[str, ...] = ()
    references: Tuple[str, ...] = ()
    scripts: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize compact Tier-1 metadata for MCP catalogs."""
        return {
            "name": self.name,
            "description": self.description,
            "workspaces": list(self.workspaces),
            "references": list(self.references),
            "scripts": list(self.scripts),
        }


def resolve_default_skills_dir() -> Optional[Path]:
    """Locate the ``skills/`` directory across dev checkouts, env overrides, and frozen bundles."""
    env_dir = os.environ.get("SPECTROVIEW_SKILLS_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "skills")
            candidates.append(Path(meipass) / "spectroview" / "resources" / "skills")

    here = Path(__file__).resolve()
    # Repo checkout: spectroview/ai_agent/m_skill_registry.py -> parents[2] / "skills"
    if len(here.parents) >= 3:
        candidates.append(here.parents[2] / "skills")
    # Optional wheel resource fallback: spectroview/resources/skills
    if len(here.parents) >= 2:
        candidates.append(here.parents[1] / "resources" / "skills")

    for cand in candidates:
        try:
            if cand.is_dir():
                return cand.resolve()
        except OSError:
            continue
    return None


def _parse_frontmatter(raw_text: str) -> Tuple[Dict[str, Any], str]:
    """Split a ``SKILL.md`` file into ``(frontmatter_dict, markdown_body)``."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text.strip()
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Invalid YAML frontmatter in skill: %s", exc)
        return {}, match.group(2).strip()
    if not isinstance(meta, dict):
        return {}, match.group(2).strip()
    return meta, match.group(2).strip()


def _strip_cli_only_sections(markdown_body: str, max_chars: int = 3200) -> str:
    """Extract concise MCP-ready guidance from ``SKILL.md``, omitting CLI-only blocks."""
    headings = list(_HEADING_RE.finditer(markdown_body))
    if not headings:
        cleaned = _FENCED_SHELL_BLOCK_RE.sub("", markdown_body).strip()
        return cleaned[:max_chars].rstrip()

    kept_chunks: List[str] = []
    pre_intro = markdown_body[: headings[0].start()].strip()
    if pre_intro:
        kept_chunks.append(pre_intro)

    skip_level: Optional[int] = None
    for idx, match in enumerate(headings):
        level = len(match.group(1))
        title_low = match.group(2).strip().lower()
        end_pos = headings[idx + 1].start() if idx + 1 < len(headings) else len(markdown_body)
        section_text = markdown_body[match.start() : end_pos].strip()

        if skip_level is not None:
            if level > skip_level:
                continue
            skip_level = None

        if any(tok in title_low for tok in _CLI_ONLY_HEADING_TOKENS):
            skip_level = level
            continue

        kept_chunks.append(section_text)

    assembled = "\n\n".join(c for c in kept_chunks if c)
    assembled = _FENCED_SHELL_BLOCK_RE.sub("", assembled)
    assembled = re.sub(r"\n{3,}", "\n\n", assembled).strip()
    if len(assembled) > max_chars:
        cutoff = assembled.rfind("\n\n", 0, max_chars)
        assembled = (assembled[:cutoff] if cutoff > max_chars // 2 else assembled[:max_chars]).rstrip()
        assembled += "\n\n*(Truncated for context efficiency; call `get_skill` for full text or references.)*"
    return assembled


class SkillRegistry:
    """Discovers, caches, selects, and loads SPECTROview domain skills."""

    def __init__(self, skills_dir: Optional[Path | str] = None) -> None:
        if skills_dir is not None:
            self._skills_dir: Optional[Path] = Path(skills_dir).expanduser().resolve()
        else:
            self._skills_dir = resolve_default_skills_dir()

        # Cache: skill_md_path -> (mtime, SkillSpec, body_text)
        self._skill_cache: Dict[Path, Tuple[float, SkillSpec, str]] = {}
        # Cache: ref_path -> (mtime, content)
        self._ref_cache: Dict[Path, Tuple[float, str]] = {}

    @property
    def skills_dir(self) -> Optional[Path]:
        """Root ``skills/`` directory being scanned, or ``None`` if absent."""
        return self._skills_dir

    # ------------------------------------------------------------------
    # Discovery & Loading
    # ------------------------------------------------------------------

    def list_skills(self) -> List[SkillSpec]:
        """Return all valid discovered skills sorted by name.

        Supports both a root-level ``skills/SKILL.md`` package and sibling
        ``skills/<skill-name>/SKILL.md`` packages.
        """
        if self._skills_dir is None or not self._skills_dir.is_dir():
            return []

        specs: List[SkillSpec] = []
        seen_names: set[str] = set()

        root_skill_md = self._skills_dir / "SKILL.md"
        if root_skill_md.is_file():
            loaded_root = self._load_skill_entry(root_skill_md)
            if loaded_root is not None:
                specs.append(loaded_root[0])
                seen_names.add(loaded_root[0].name.lower())

        try:
            subdirs = sorted(
                p for p in self._skills_dir.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
        except OSError:
            subdirs = []

        for subdir in subdirs:
            skill_md = subdir / "SKILL.md"
            if not skill_md.is_file():
                continue
            loaded = self._load_skill_entry(skill_md)
            if loaded is not None and loaded[0].name.lower() not in seen_names:
                specs.append(loaded[0])
                seen_names.add(loaded[0].name.lower())

        specs.sort(key=lambda s: s.name)
        return specs

    def get_skill_spec(self, skill_name: str) -> Optional[SkillSpec]:
        """Look up a single ``SkillSpec`` by canonical name."""
        key = (skill_name or "").strip().lower()
        if not key:
            return None
        for spec in self.list_skills():
            if spec.name.lower() == key:
                return spec
        return None

    def load_skill_content(
        self,
        skill_name: str,
        *,
        reference: Optional[str] = None,
        mode: str = "mcp",
        max_chars: int = 3200,
    ) -> Dict[str, Any]:
        """Load a skill's instructions or one of its ``references/*.md`` documents.

        Raises ``KeyError`` if the skill or reference does not exist, or
        ``ValueError`` if *reference* attempts path traversal.
        """
        spec = self.get_skill_spec(skill_name)
        if spec is None:
            available = [s.name for s in self.list_skills()]
            raise KeyError(
                f"Unknown skill {skill_name!r}. Available skills: {available}."
            )

        if reference:
            ref_clean = reference.strip().replace("\\", "/")
            if ref_clean.startswith("references/"):
                ref_clean = ref_clean.removeprefix("references/")
            if "/" in ref_clean or ".." in ref_clean or not ref_clean.endswith(".md"):
                raise ValueError(
                    f"Invalid reference filename {reference!r}. Pass a bare '*.md' filename from {list(spec.references)}."
                )
            ref_dir = (spec.skill_dir / "references").resolve()
            ref_path = (ref_dir / ref_clean).resolve()
            if ref_path.parent != ref_dir or not ref_path.is_file():
                raise KeyError(
                    f"Reference {ref_clean!r} not found in skill {spec.name!r}. Available: {list(spec.references)}."
                )
            return {
                "skill": spec.name,
                "reference": ref_clean,
                "content": self._read_cached_text(ref_path),
                "available_references": list(spec.references),
            }

        entry = self._load_skill_entry(spec.skill_dir / "SKILL.md")
        body = entry[1] if entry is not None else ""
        norm_mode = (mode or "mcp").strip().lower()
        if norm_mode not in ("mcp", "full"):
            raise ValueError(f"Unsupported mode {mode!r}. Expected 'mcp' or 'full'.")

        content = (
            _strip_cli_only_sections(body, max_chars=max_chars)
            if norm_mode == "mcp"
            else body
        )
        return {
            "skill": spec.name,
            "description": spec.description,
            "mode": norm_mode,
            "workspaces": list(spec.workspaces),
            "available_references": list(spec.references),
            "content": content,
        }

    # ------------------------------------------------------------------
    # Intelligent Turn-Level Selection & Prompt Rendering
    # ------------------------------------------------------------------

    def select_relevant_skills(
        self,
        user_text: str,
        *,
        recent_user_messages: Sequence[str] = (),
        active_workspace: str = "",
        max_skills: int = 2,
        min_score: float = 3.0,
    ) -> List[SkillSpec]:
        """Deterministically rank and select up to *max_skills* relevant skills.

        Returns ``[]`` for trivial or non-matching turns so zero tokens are
        added when domain guidance is unnecessary.
        """
        query = (user_text or "").strip()
        if not query or max_skills <= 0 or _TRIVIAL_TURN_RE.match(query):
            return []

        skills = self.list_skills()
        if not skills:
            return []

        query_low = query.lower()
        query_words = set(re.findall(r"[a-z0-9_+-]{2,}", query_low))
        recent_low = " ".join(m for m in recent_user_messages[-2:] if m).lower()
        recent_words = set(re.findall(r"[a-z0-9_+-]{2,}", recent_low))
        ws_low = (active_workspace or "").strip().lower()

        scored: List[Tuple[float, SkillSpec]] = []
        for spec in skills:
            score = 0.0
            # Direct name mention always activates the skill
            if spec.name.lower() in query_low:
                score += 12.0

            for trig in spec.triggers:
                t_low = trig.lower().strip()
                if not t_low:
                    continue
                if " " in t_low or "-" in t_low:
                    if t_low in query_low:
                        score += 3.0
                    elif recent_low and t_low in recent_low:
                        score += 0.8
                else:
                    if t_low in query_words:
                        score += 1.6
                    elif t_low in recent_words:
                        score += 0.4

            if score > 0.0 and ws_low and ws_low in spec.workspaces:
                score += 0.75

            if score >= min_score:
                scored.append((score, spec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [spec for _, spec in scored[:max_skills]]

    def render_active_skills_block(
        self,
        skills: Sequence[SkillSpec],
        *,
        per_skill_max_chars: int = 2400,
    ) -> str:
        """Render preloaded MCP skill playbooks for ``# Live SPECTROview Context``."""
        if not skills:
            return ""

        blocks: List[str] = [
            "## Active Domain Skills",
            (
                "The following SPECTROview domain skill guidance is preloaded for this request "
                "(do NOT call `get_skill` for these skills unless fetching one of their `references` files):"
            ),
        ]
        for spec in skills:
            payload = self.load_skill_content(
                spec.name, mode="mcp", max_chars=per_skill_max_chars
            )
            refs_note = (
                f" (on-demand references via `get_skill(skill_name={spec.name!r}, reference=...)`: "
                f"{', '.join(spec.references)})"
                if spec.references
                else ""
            )
            blocks.append(f"### Skill: `{spec.name}`{refs_note}\n\n{payload['content']}")
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _load_skill_entry(self, skill_md: Path) -> Optional[Tuple[SkillSpec, str]]:
        try:
            mtime = skill_md.stat().st_mtime
        except OSError:
            return None

        cached = self._skill_cache.get(skill_md)
        if cached is not None and cached[0] >= mtime:
            return cached[1], cached[2]

        try:
            raw = skill_md.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not read skill %s: %s", skill_md, exc)
            return None

        meta, body = _parse_frontmatter(raw)
        name = str(meta.get("name") or skill_md.parent.name).strip()
        description = str(meta.get("description") or "").strip()
        if not _SKILL_NAME_RE.match(name) or not description:
            logger.warning("Skipping malformed skill %s (missing valid name/description)", skill_md)
            return None

        raw_triggers = meta.get("triggers") or []
        if isinstance(raw_triggers, str):
            raw_triggers = [t.strip() for t in raw_triggers.split(",") if t.strip()]
        triggers = tuple(str(t).strip() for t in raw_triggers if str(t).strip())

        raw_ws = meta.get("workspaces") or []
        if isinstance(raw_ws, str):
            raw_ws = [w.strip().lower() for w in raw_ws.split(",") if w.strip()]
        workspaces = tuple(
            str(w).strip().lower()
            for w in raw_ws
            if str(w).strip().lower() in ("spectra", "maps", "graphs")
        )

        ref_dir = skill_md.parent / "references"
        refs: Tuple[str, ...] = ()
        if ref_dir.is_dir():
            try:
                refs = tuple(sorted(p.name for p in ref_dir.glob("*.md") if p.is_file()))
            except OSError:
                refs = ()

        scripts_dir = skill_md.parent / "scripts"
        scripts: Tuple[str, ...] = ()
        if scripts_dir.is_dir():
            try:
                scripts = tuple(
                    sorted(
                        p.name
                        for p in scripts_dir.glob("*.py")
                        if p.is_file() and not p.name.startswith("_")
                    )
                )
            except OSError:
                scripts = ()

        spec = SkillSpec(
            name=name,
            description=description,
            skill_dir=skill_md.parent.resolve(),
            triggers=triggers,
            workspaces=workspaces,
            references=refs,
            scripts=scripts,
        )
        self._skill_cache[skill_md] = (mtime, spec, body)
        return spec, body

    def _read_cached_text(self, path: Path) -> str:
        mtime = path.stat().st_mtime
        cached = self._ref_cache.get(path)
        if cached is not None and cached[0] >= mtime:
            return cached[1]
        text = path.read_text(encoding="utf-8")
        self._ref_cache[path] = (mtime, text)
        return text
