"""Tests for the AI Chat panel's collapsible tool-activity timeline and widgets."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from spectroview.ai_features.chat.m_conversation import MConversation
from spectroview.ai_features.chat.v_chat_panel import VChatPanel, _MessageCard
from spectroview.ai_features.chat.v_chat_widgets import (
    _AgentStepsSection,
    _ToolCallItem,
    format_duration,
    format_json_payload,
    summarize_tool_args,
)
from spectroview.ai_features.chat.vm_chat import VMChat
from spectroview.i18n import set_language
from spectroview.model.m_settings import MSettings
from spectroview.view.theme import ThemeManager


def _tool_call(name: str, arguments: dict | str, call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class _ScriptedLLM:
    """Synchronous scripted LLM client driving multi-turn agent flows."""

    def __init__(self, script: list[tuple[str, list]]) -> None:
        self._script = list(script)
        self.calls: list[dict] = []
        self.cancelled = 0

    def is_available(self) -> bool:
        return True

    def is_busy(self) -> bool:
        return False

    def get_models(self) -> list[str]:
        return ["fake-model"]

    def set_provider(self, provider, api_key="", base_url="", model="") -> None:
        pass

    def cancel(self) -> None:
        self.cancelled += 1

    def chat(
        self,
        model,
        messages,
        on_chunk,
        on_done,
        on_error,
        tools=None,
        parent=None,
        request_options=None,
        on_thinking_chunk=None,
    ) -> None:
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        if not self._script:
            raise AssertionError("Script exhausted")
        text, tool_calls = self._script.pop(0)
        if text:
            on_chunk(text)
        on_done(text, tool_calls)


@pytest.fixture
def chat_panel(qapp, monkeypatch):
    monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
    panel = VChatPanel()
    panel.vm.set_dataframes(
        {"fit_results": pd.DataFrame({"Slot": [1, 2], "fwhm_Si": [1.0, 2.0]})},
        "fit_results",
    )
    yield panel
    panel.vm.shutdown()
    panel.close()


def _message_cards(panel: VChatPanel) -> list[_MessageCard]:
    cards: list[_MessageCard] = []
    for i in range(panel.messages_layout.count()):
        w = panel.messages_layout.itemAt(i).widget()
        if w is None:
            continue
        if isinstance(w, _MessageCard):
            cards.append(w)
        else:
            cards.extend(w.findChildren(_MessageCard))
    return cards


class TestFormattingHelpers:
    def test_format_duration(self):
        assert format_duration(None) == ""
        assert format_duration(0) == "0 ms"
        assert format_duration(42) == "42 ms"
        assert format_duration(999) == "999 ms"
        assert format_duration(1250) == "1.2 s"
        assert format_duration(65_000) == "1m 5s"

    def test_summarize_tool_args_prioritizes_domain_keys(self):
        summary = summarize_tool_args({
            "grid": True,
            "plot_style": "scatter",
            "x": "Slot",
            "y": ["E12g", "A1g"],
            "df_name": "fit_results",
        })
        assert summary.startswith("df_name=fit_results")
        assert "plot_style=scatter" in summary
        assert "x=Slot" in summary
        assert summarize_tool_args({}) == ""
        assert summarize_tool_args(None) == ""
        assert "wafer7" in summarize_tool_args(json.dumps({"map_name": "wafer7"}))

    def test_format_json_payload_pretty_and_truncates(self):
        pretty, trunc = format_json_payload('{"ok":true,"n":3}', max_chars=200)
        assert trunc is False
        assert '  "ok": true' in pretty

        plain, trunc = format_json_payload("plain text output", max_chars=200)
        assert trunc is False
        assert plain == "plain text output"

        big = json.dumps({"data": "x" * 5000})
        preview, trunc = format_json_payload(big, max_chars=4000)
        assert trunc is True
        assert len(preview) == 4000


class TestMultiTurnSeparation:
    def test_intermediate_narrations_are_separated_from_final_answer(self, chat_panel):
        """Regression test: intermediate turn texts must not concatenate into one paragraph."""
        script = [
            (
                "Turn 1 inspecting dataset.",
                [_tool_call("query_dataframe", {"query": "Slot == 1"}, "c1")],
            ),
            (
                "Turn 2 computing stats.",
                [_tool_call("get_statistics", {"columns": ["fwhm_Si"]}, "c2")],
            ),
            ("Final answer: analysis complete.", []),
        ]
        chat_panel.vm._client = _ScriptedLLM(script)
        chat_panel.edit_input.setPlainText("Analyze wafer")
        chat_panel._on_send()

        cards = [c for c in _message_cards(chat_panel) if c._role == "assistant"]
        assert len(cards) == 1
        card = cards[0]

        assert card.steps_section is not None
        assert not card.steps_section.isHidden()
        assert card.steps_section.narration_texts() == [
            "Turn 1 inspecting dataset.",
            "Turn 2 computing stats.",
        ]
        assert "Turn 1 inspecting dataset.Turn 2" not in card._raw_text

        tools = card.steps_section.tool_items
        assert len(tools) == 2
        assert [t.tool_name for t in tools] == ["query_dataframe", "get_statistics"]
        assert all(t.status == "success" for t in tools)
        assert all(not t.is_expanded() for t in tools)
        assert all(t.duration_ms is not None for t in tools)

        assert card._raw_text == "Final answer: analysis complete."
        assert not card.content_view.isHidden()
        assert not card._steps_divider.isHidden()

    def test_plain_single_turn_answer_hides_steps_section(self, chat_panel):
        chat_panel.vm._client = _ScriptedLLM([("Simple direct answer.", [])])
        chat_panel.edit_input.setPlainText("Hello")
        chat_panel._on_send()

        card = [c for c in _message_cards(chat_panel) if c._role == "assistant"][-1]
        assert card.steps_section.isHidden()
        assert card._steps_divider.isHidden()
        assert card._raw_text == "Simple direct answer."


class TestToolCallItemInteractions:
    def test_running_to_success_and_error_transitions(self, qapp):
        item = _ToolCallItem("c1", "detect_peaks", {"xmin": 350, "xmax": 450})
        try:
            assert item.status == "running"
            assert item._run_timer.isActive()
            assert item._details_container is None

            item.set_finished('{"ok": true, "peaks": [385.1]}', is_error=False, duration_ms=128)
            assert item.status == "success"
            assert item.is_error is False
            assert item.duration_ms == 128
            assert not item._run_timer.isActive()
            assert "128 ms" in item._lbl_badge.text()

            item.set_finished('{"ok": false, "error": "boom"}', is_error=True, duration_ms=15)
            assert item.status == "error"
            assert item.is_error is True
            assert "Failed" in item._lbl_badge.text()
        finally:
            item.close()
            item.deleteLater()

    def test_lazy_expand_collapse_and_full_output_button(self, qapp):
        large_result = json.dumps({"ok": True, "payload": "A" * 5000})
        item = _ToolCallItem("c2", "get_spectrum", {"dataset_id": "wafer7"})
        try:
            item.set_finished(large_result, is_error=False, duration_ms=80)
            assert item._details_container is None
            assert not item.is_expanded()

            # Expand builds drawer lazily with truncation button
            item.toggle_expanded()
            assert item.is_expanded()
            assert item._details_container is not None
            assert not item._details_container.isHidden()
            assert "wafer7" in item._args_edit.toPlainText()
            assert not item._btn_show_full.isHidden()
            assert len(item._result_edit.toPlainText()) == _ToolCallItem.MAX_PREVIEW_CHARS

            # Clicking "Show full output" loads entire formatted text
            item._btn_show_full.click()
            assert item._btn_show_full.isHidden()
            assert len(item._result_edit.toPlainText()) > 5000

            # Second toggle collapses drawer
            item.toggle_expanded()
            assert not item.is_expanded()
            assert item._details_container.isHidden()
        finally:
            item.close()
            item.deleteLater()

    def test_steps_section_collapse_shows_tool_preview(self, qapp):
        section = _AgentStepsSection()
        try:
            section.start_tool_call("c1", "list_datasets", {})
            section.finish_tool_call("c1", "list_datasets", {}, "ok", False, 10)
            section.start_tool_call("c2", "detect_peaks", {})
            section.finish_tool_call("c2", "detect_peaks", {}, "ok", False, 25)
            section.start_tool_call("c3", "plot_graph", {})
            section.finish_tool_call("c3", "plot_graph", {}, "ok", False, 15)

            assert section.is_expanded()
            section.toggle_expanded()
            assert not section.is_expanded()
            summary = section._lbl_summary.text()
            assert "3 tool calls" in summary
            assert "list_datasets, detect_peaks, +1" in summary
            assert "50 ms" in summary
        finally:
            section.close()
            section.deleteLater()


class TestErrorAndCancelPreservation:
    def test_max_turns_preserves_completed_steps_card(self, chat_panel):
        chat_panel.vm.set_max_agent_turns(2)
        script = [
            (
                f"Step {i} checking.",
                [_tool_call("query_dataframe", {"query": "Slot == 1"}, f"c{i}")],
            )
            for i in range(5)
        ]
        chat_panel.vm._client = _ScriptedLLM(script)
        chat_panel.edit_input.setPlainText("Run long task")
        chat_panel._on_send()

        assistant_cards = [c for c in _message_cards(chat_panel) if c._role == "assistant"]
        error_cards = [c for c in _message_cards(chat_panel) if c._role == "error"]
        assert len(assistant_cards) == 1
        assert len(error_cards) == 1
        assert "maximum turns" in error_cards[0]._raw_text

        card = assistant_cards[0]
        assert card.steps_section.tool_count == 2
        assert all(not t._run_timer.isActive() for t in card.steps_section.tool_items)

    def test_cancel_stops_running_tool_batch_and_marks_card(self, chat_panel):
        chat_panel._active_card = chat_panel._add_ai_card("", timestamp="2026-12-20T22:00:00")
        chat_panel._on_tool_call_started("c1", "slow_tool", {"id": 1})
        item = chat_panel._active_card.steps_section.tool_items[0]
        assert item.status == "running"
        assert item._run_timer.isActive()

        chat_panel._on_error("Stopped due to error")
        assert item.status == "cancelled"
        assert not item._run_timer.isActive()
        assert len([c for c in _message_cards(chat_panel) if c._role == "assistant"]) == 1

    def test_vm_cancel_aborts_remaining_tools_in_batch(self, qapp):
        vm = VMChat()
        executed = []

        def fake_run(tc):
            executed.append(tc["function"]["name"])
            vm.cancel()
            return tc["id"], tc["function"]["name"], "ok"

        vm._run_tool_call = fake_run  # type: ignore[method-assign]
        try:
            fake = _ScriptedLLM([
                (
                    "Running batch",
                    [
                        _tool_call("tool_a", {}, "a1"),
                        _tool_call("tool_b", {}, "b2"),
                    ],
                )
            ])
            vm._client = fake
            vm.process_query("go")
            assert executed == ["tool_a"]
            assert len(fake.calls) == 1
        finally:
            vm.shutdown()


class TestHistoryReloadAndLegacyCompatibility:
    def test_reload_modern_and_legacy_conversations(self, chat_panel, tmp_path):
        # Modern conversation with full metadata
        modern = MConversation()
        modern.add_message("user", "Inspect wafers")
        modern.add_message(
            "assistant",
            "Checking loaded maps.",
            tool_calls=[_tool_call("list_datasets", {"workspace": "maps"}, "t1")],
        )
        modern.add_message(
            "tool",
            '{"ok": true, "datasets": ["w4"]}',
            is_hidden=True,
            tool_call_id="t1",
            tool_name="list_datasets",
            duration_ms=42,
            is_error=False,
        )
        modern.add_message(
            "assistant",
            "Trying invalid query.",
            tool_calls=[_tool_call("query_dataframe", {"query": "bad"}, "t2")],
        )
        modern.add_message(
            "tool",
            "Error: syntax error in query",
            is_hidden=True,
            tool_call_id="t2",
            tool_name="query_dataframe",
            duration_ms=7,
            is_error=True,
        )
        modern.add_message("assistant", "All done.")
        modern.save(str(tmp_path))

        reloaded = MConversation(modern._filepath)
        chat_panel.vm.load_conversation(reloaded)

        assistant_cards = [c for c in _message_cards(chat_panel) if c._role == "assistant"]
        assert len(assistant_cards) == 1
        card = assistant_cards[0]
        assert not card.steps_section.isHidden()
        assert not card.steps_section.is_expanded()  # collapsed by default on history load
        assert card.steps_section.narration_texts() == [
            "Checking loaded maps.",
            "Trying invalid query.",
        ]
        tools = card.steps_section.tool_items
        assert len(tools) == 2
        assert tools[0].status == "success"
        assert tools[0].duration_ms == 42
        assert tools[1].status == "error"
        assert tools[1].is_error is True
        assert card._raw_text == "All done."

        # Legacy conversation JSON lacking tool_name / duration_ms / is_error
        legacy_path = tmp_path / "legacy.json"
        legacy_path.write_text(
            json.dumps({
                "id": "legacy-1",
                "title": "Legacy Chat",
                "messages": [
                    {"role": "user", "content": "hi", "timestamp": "2026-01-01T10:00:00"},
                    {
                        "role": "assistant",
                        "content": "Step 1.",
                        "timestamp": "2026-01-01T10:00:01",
                        "tool_calls": [_tool_call("plot_graph", {"x": "a"}, "old1")],
                    },
                    {
                        "role": "tool",
                        "content": "Error: missing column",
                        "is_hidden": True,
                        "tool_call_id": "old1",
                        "timestamp": "2026-01-01T10:00:02",
                    },
                    {
                        "role": "assistant",
                        "content": "Recovered.",
                        "timestamp": "2026-01-01T10:00:03",
                    },
                ],
            }),
            encoding="utf-8",
        )
        legacy = MConversation(str(legacy_path))
        chat_panel.vm.load_conversation(legacy)

        card = [c for c in _message_cards(chat_panel) if c._role == "assistant"][0]
        assert card.steps_section.tool_count == 1
        assert card.steps_section.tool_items[0].is_error is True
        assert card.steps_section.tool_items[0].duration_ms is None
        assert card._raw_text == "Recovered."


class TestThemesAndLanguages:
    @pytest.mark.parametrize("theme_key", ["dark", "gray", "light", "classic_dark", "classic_light"])
    def test_apply_theme_with_expanded_tool_step(self, chat_panel, qapp, theme_key):
        card = chat_panel._add_ai_card("", timestamp="2026-12-20T22:00:00")
        card.promote_streaming_to_step("Checking data.")
        card.start_tool_call("c1", "list_datasets", {"workspace": "maps"})
        card.finish_tool_call("c1", "list_datasets", {"workspace": "maps"}, '{"ok": true}', False, 33)
        card.steps_section.tool_items[0].set_expanded(True)
        card.set_text("Done.")

        prev_instance = ThemeManager._instance
        try:
            mgr = ThemeManager(MSettings())
            mgr.apply(theme_key)
            chat_panel.apply_theme(theme_key)
            assert card.steps_section.tool_items[0].is_expanded()
        finally:
            ThemeManager._instance = prev_instance
            qapp.setStyleSheet("")

    @pytest.mark.parametrize("lang", ["en", "fr", "zh", "de", "ru"])
    def test_live_language_switch_with_tool_steps(self, chat_panel, lang):
        card = chat_panel._add_ai_card("", timestamp="2026-12-20T22:00:00")
        card.start_tool_call("c1", "detect_peaks", {"xmin": 350})
        card.finish_tool_call("c1", "detect_peaks", {"xmin": 350}, '{"ok": true}', False, 20)
        card.steps_section.tool_items[0].set_expanded(True)
        try:
            set_language(lang, persist=False)
            assert card.steps_section._lbl_summary.text()
        finally:
            set_language("en", persist=False)
