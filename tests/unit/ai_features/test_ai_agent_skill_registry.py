"""Unit tests for progressive-disclosure SkillRegistry, MCP skill tools, and VMChat routing."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.skills.m_skill_registry import SkillRegistry
from spectroview.ai_features.mcp.server import create_desktop_mcp_server
from spectroview.ai_features.chat.vm_chat import VMChat

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestSkillRegistryDiscoveryAndRouting:
    def test_discovers_root_and_sibling_skills(self):
        reg = SkillRegistry()
        assert reg.skills_dir == (REPO_ROOT / "skills").resolve()
        names = [s.name for s in reg.list_skills()]
        assert names == [
            "spectroview-publication-plotting",
            "spectroview-raman-pl-interpretation",
            "spectroview-spectroscopy",
        ]

        primary = reg.get_skill_spec("spectroview-spectroscopy")
        assert primary is not None
        assert primary.skill_dir == (REPO_ROOT / "skills").resolve()
        assert "api_and_models.md" in primary.references
        assert "fit_spectra.py" in primary.scripts
        assert "_common.py" not in primary.scripts

        interp = reg.get_skill_spec("spectroview-raman-pl-interpretation")
        assert interp is not None
        assert "material_modes_and_physics.md" in interp.references

        plotting = reg.get_skill_spec("spectroview-publication-plotting")
        assert plotting is not None
        assert "plot_styles_and_recipes.md" in plotting.references

    def test_mcp_mode_strips_cli_blocks_and_respects_budget(self):
        reg = SkillRegistry()
        mcp_data = reg.load_skill_content("spectroview-spectroscopy", mode="mcp", max_chars=2400)
        full_data = reg.load_skill_content("spectroview-spectroscopy", mode="full")
        assert "Mode 2 — Headless CLI Scripts" not in mcp_data["content"]
        assert "Mode 2 — Headless CLI Scripts" in full_data["content"]
        assert len(mcp_data["content"]) < len(full_data["content"])
        assert len(mcp_data["content"]) <= 2500

    def test_load_reference_and_reject_traversal(self):
        reg = SkillRegistry()
        ref = reg.load_skill_content(
            "spectroview-raman-pl-interpretation",
            reference="material_modes_and_physics.md",
        )
        assert "520.7" in ref["content"]
        assert "MoS" in ref["content"]

        with pytest.raises(ValueError, match="Invalid reference filename"):
            reg.load_skill_content("spectroview-spectroscopy", reference="../SKILL.md")

        with pytest.raises(KeyError, match="Unknown skill"):
            reg.load_skill_content("nonexistent-skill")

    def test_mtime_cache_reloads_updated_skill(self, tmp_path: Path):
        skill_dir = tmp_path / "demo-skill"
        skill_dir.mkdir()
        md_path = skill_dir / "SKILL.md"
        md_path.write_text(
            "---\nname: demo-skill\ndescription: First version.\ntriggers:\n  - demo\n---\nBody v1\n",
            encoding="utf-8",
        )
        reg = SkillRegistry(skills_dir=tmp_path)
        assert reg.get_skill_spec("demo-skill").description == "First version."

        md_path.write_text(
            "---\nname: demo-skill\ndescription: Second version.\ntriggers:\n  - demo\n---\nBody v2\n",
            encoding="utf-8",
        )
        # Ensure mtime advances even on fast filesystems
        stat = md_path.stat()
        import os
        os.utime(md_path, (stat.st_atime + 2, stat.st_mtime + 2))
        assert reg.get_skill_spec("demo-skill").description == "Second version."

    def test_select_relevant_skills_and_zero_token_trivial_turns(self):
        reg = SkillRegistry()

        # Trivial greetings / simple UI actions -> 0 skills
        assert reg.select_relevant_skills("hello") == []
        assert reg.select_relevant_skills("delete all graphs") == []
        assert reg.select_relevant_skills("undo graph") == []

        # Fitting / baseline request -> spectroscopy skill
        s_fit = [s.name for s in reg.select_relevant_skills("Subtract arpls baseline and batch fit MoS2 Raman map")]
        assert "spectroview-spectroscopy" in s_fit

        # Interpretation request -> interpretation skill
        s_int = [s.name for s in reg.select_relevant_skills("Interpret the MoS2 peak shift for strain vs doping")]
        assert "spectroview-raman-pl-interpretation" in s_int

        # Publication multi-panel plotting -> plotting skill
        s_plt = [s.name for s in reg.select_relevant_skills("Compose a multi-panel publication figure and export PDF with Nature preset")]
        assert "spectroview-publication-plotting" in s_plt


class TestSkillMCPAndVMChatIntegration:
    def test_desktop_mcp_exposes_skills_resource_and_get_skill_tool(self):
        async def _run():
            server = create_desktop_mcp_server(RecordingContext())
            async with InMemoryTransport(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.read_resource("spectroview://skills")
                    catalog = json.loads(res.contents[0].text)
                    tool_out = await session.call_tool(
                        "get_skill",
                        {
                            "skill_name": "spectroview-publication-plotting",
                            "reference": "plot_styles_and_recipes.md",
                        },
                    )
                    bad_out = await session.call_tool(
                        "get_skill",
                        {"skill_name": "spectroview-spectroscopy", "reference": "../../pyproject.toml"},
                    )
                    return catalog, json.loads(tool_out.content[0].text), json.loads(bad_out.content[0].text)

        catalog, tool_payload, bad_payload = asyncio.run(_run())
        assert catalog["ok"] is True
        assert catalog["result"]["count"] == 3
        assert tool_payload["ok"] is True
        assert "corr_matrix" in tool_payload["result"]["content"]
        assert bad_payload["ok"] is False
        assert bad_payload["error"]["code"] == "INVALID_SKILL_REQUEST"

    def test_vm_chat_preserves_static_prefix_and_injects_skills_in_tail(self, qapp):
        vm = VMChat()
        try:
            vm.set_small_model_mode(False)
            static_base, dyn_base = vm._build_system_prompt_parts()
            assert "## Active Domain Skills" not in static_base
            assert "## Active Domain Skills" not in dyn_base

            vm._active_turn_skills = vm.select_skills_for_turn(
                "Interpret the MoS2 Raman strain shift and fit peaks with Lorentzian"
            )
            assert len(vm._active_turn_skills) >= 1
            static_with, dyn_with = vm._build_system_prompt_parts()
            # Static prefix MUST stay byte-identical for prompt caching!
            assert static_with == static_base
            assert "## Active Domain Skills" in dyn_with
            assert "spectroview-raman-pl-interpretation" in dyn_with

            # Small-model mode skips automatic skill injection to protect tight budgets
            vm.set_small_model_mode(True)
            assert vm.select_skills_for_turn("Interpret MoS2 Raman strain shift") == []
        finally:
            vm.shutdown()
