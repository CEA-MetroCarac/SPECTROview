"""Architectural, import-boundary, and resource-path tests for spectroview.ai_features."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest


AI_FEATURES_ROOT = (
    Path(__file__).resolve().parents[3] / "spectroview" / "ai_features"
)
REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "subpkg",
    [
        "spectroview.ai_features",
        "spectroview.ai_features.agent",
        "spectroview.ai_features.chat",
        "spectroview.ai_features.llm",
        "spectroview.ai_features.mcp",
        "spectroview.ai_features.skills",
        "spectroview.ai_features.stt",
        "spectroview.ai_features.utils",
    ],
)
def test_subpackages_import_cleanly(subpkg: str) -> None:
    mod = importlib.import_module(subpkg)
    assert mod is not None


@pytest.mark.parametrize(
    "rel_path",
    [
        "chat/m_conversation.py",
        "chat/m_conversation_store.py",
        "llm/m_prompt_manager.py",
        "skills/m_skill_registry.py",
        "skills/m_skill_manager.py",
        "agent/commands.py",
        "agent/ports.py",
        "utils/cache.py",
        "utils/df_summary.py",
        "utils/plot_utils.py",
        "utils/safe_eval.py",
        "utils/security.py",
    ],
)
def test_pure_python_and_model_modules_have_no_qtwidgets_imports(rel_path: str) -> None:
    src_path = AI_FEATURES_ROOT / rel_path
    assert src_path.is_file(), f"Missing module: {src_path}"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6.QtWidgets"), (
                    f"{rel_path} imports {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6.QtWidgets"), (
                f"{rel_path} imports from {node.module}"
            )


def test_prompt_manager_default_base_resolves_to_ai_features() -> None:
    from spectroview.ai_features.llm.m_prompt_manager import PromptManager

    mgr = PromptManager()
    assert mgr._base == AI_FEATURES_ROOT
    assert mgr.model_config
    assert mgr.load_prompt("system")


def test_resolve_default_skills_dir_finds_repo_skills() -> None:
    from spectroview.ai_features.skills import resolve_default_skills_dir

    skills_dir = resolve_default_skills_dir()
    assert skills_dir is not None
    assert skills_dir == (REPO_ROOT / "skills").resolve()
    assert (skills_dir / "SKILL.md").is_file()


def test_mcp_server_config_resolves_new_factory_path() -> None:
    from spectroview.ai_features.mcp.config import load_server_specs

    specs = load_server_specs()
    assert specs
    by_id = {s.id: s for s in specs}
    assert "spectroview" in by_id
    assert (
        by_id["spectroview"].factory
        == "spectroview.ai_features.mcp.server:create_desktop_mcp_server"
    )


def test_security_package_root_resolves_to_spectroview() -> None:
    from spectroview.ai_features.utils.security import _PACKAGE_ROOT

    assert _PACKAGE_ROOT == AI_FEATURES_ROOT.parent
    assert (_PACKAGE_ROOT / "__init__.py").is_file()


def test_chat_panel_reexports_extracted_widgets(qapp) -> None:
    from spectroview.ai_features.chat import v_chat_panel, v_chat_widgets

    for name in (
        "_AgentStepsSection",
        "_ChatLineEdit",
        "_ComposerFrame",
        "_MarkdownView",
        "_MessageCard",
        "_ThinkingDots",
    ):
        assert getattr(v_chat_panel, name) is getattr(v_chat_widgets, name)


def test_no_loose_python_modules_at_ai_features_root() -> None:
    py_files = sorted(p.name for p in AI_FEATURES_ROOT.glob("*.py"))
    assert py_files == ["__init__.py"]
