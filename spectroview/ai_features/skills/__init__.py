"""Dual-source AI Skills subsystem (built-in and user-defined skills).

Pure Python / stdlib + PyYAML only — zero Qt widget or heavy SDK imports.
"""
from __future__ import annotations

from spectroview.ai_features.skills.m_skill_registry import (
    SkillDiagnostic,
    SkillDisabledError,
    SkillRegistry,
    SkillSpec,
    resolve_default_skills_dir,
)

__all__ = [
    "SkillDiagnostic",
    "SkillDisabledError",
    "SkillRegistry",
    "SkillSpec",
    "resolve_default_skills_dir",
]
