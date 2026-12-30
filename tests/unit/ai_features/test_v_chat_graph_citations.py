"""Tests for clickable graph/figure citations in the AI Chat window."""

from __future__ import annotations

import pandas as pd
import pytest
from PySide6.QtCore import QUrl

from spectroview.ai_features.chat.m_conversation import MConversation
from spectroview.ai_features.chat.v_chat_panel import VChatPanel, _MessageCard
from spectroview.ai_features.chat.v_chat_widgets import (
    _MarkdownView,
    linkify_graph_citations,
    parse_graph_citation_url,
)
from spectroview.ai_features.chat.vm_chat import ChatResult, VMChat


class TestGraphCitationParsingAndLinkification:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("spectroview://graph/1", 1),
            ("spectroview://graph/42/", 42),
            ("plume-spectroview://graph/7", 7),
            ("SPECTROVIEW://GRAPH/3?tab=graphs", 3),
            ("spectroview://graph/0", None),
            ("spectroview://graph/-2", None),
            ("spectroview://graphs/detail", None),
            ("https://example.com/graph/1", None),
            ("", None),
        ],
    )
    def test_parse_graph_citation_url(self, url, expected):
        assert parse_graph_citation_url(url) == expected

    def test_decorates_explicit_markdown_citation_links(self):
        html = '<p>See <a href="spectroview://graph/1">Figure 1 (Graph #1)</a> and <a href="plume-spectroview://graph/2">Graph #2</a>.</p>'
        out = linkify_graph_citations(html)
        assert 'class="graph-cite"' in out
        assert out.count('class="graph-cite"') == 2

    def test_auto_linkifies_plain_text_and_chained_references(self):
        html = "<p>Compare Graph #1, Graph 2, and Graphs #3, #4 and #5.</p>"
        out = linkify_graph_citations(html)
        for gid in (1, 2, 3, 4, 5):
            assert f'href="spectroview://graph/{gid}"' in out

    @pytest.mark.parametrize(
        "snippet",
        [
            "<p>Voir Graphique #2 pour la tendance.</p>",
            "<p>Siehe Diagramm #3 für Details.</p>",
            "<p>См. График #4 ниже.</p>",
            "<p>详见图表 #5。</p>",
        ],
    )
    def test_auto_linkifies_multilingual_graph_labels(self, snippet):
        out = linkify_graph_citations(snippet)
        assert 'class="graph-cite"' in out
        assert "spectroview://graph/" in out

    def test_skips_code_pre_and_existing_links(self):
        html = (
            "<p>Use <code>Graph #1</code> or <pre>plot Graph #2</pre> "
            'or <a href="https://example.com">Graph #3</a>, not Graph #0.</p>'
        )
        out = linkify_graph_citations(html)
        assert "spectroview://graph/" not in out


class TestMarkdownViewCitations:
    def test_anchor_click_emits_graph_id_and_preserves_document(self, qapp):
        view = _MarkdownView()
        try:
            view.set_markdown("Peak shift shown in [Graph #2](spectroview://graph/2) and Graph #5.")
            html_before = view.toHtml()
            assert "spectroview://graph/2" in html_before
            assert "spectroview://graph/5" in html_before

            emitted = []
            view.graph_citation_clicked.connect(emitted.append)
            view.anchorClicked.emit(QUrl("spectroview://graph/2"))
            assert emitted == [2]
            # Document must NOT be cleared/navigated away
            assert "Peak shift shown in" in view.toPlainText()

            view.highlighted.emit(QUrl("spectroview://graph/5"))
            assert "Graph #5" in view.toolTip()
            view.highlighted.emit(QUrl(""))
            assert view.toolTip() == ""
        finally:
            view.close()
            view.deleteLater()

    def test_panel_citations_clickable_after_result_and_history_reload(self, qapp, monkeypatch, tmp_path):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            clicked = []
            panel.graph_citation_clicked.connect(clicked.append)

            # Live result
            panel._active_card = panel._add_ai_card("")
            panel.vm._conversation.add_message("user", "Analyze")
            panel.vm._conversation.add_message(
                "assistant",
                "Trend confirmed in [Figure 1 (Graph #1)](spectroview://graph/1) and Graph #3.",
            )
            panel._on_result_ready(
                ChatResult(
                    action="answer",
                    text_summary="Trend confirmed in [Figure 1 (Graph #1)](spectroview://graph/1) and Graph #3.",
                )
            )
            cards = [
                panel.messages_layout.itemAt(i).widget()
                for i in range(panel.messages_layout.count())
                if isinstance(panel.messages_layout.itemAt(i).widget(), _MessageCard)
            ]
            ai_card = [c for c in cards if c._role == "assistant"][-1]
            ai_card.content_view.anchorClicked.emit(QUrl("spectroview://graph/1"))
            assert clicked == [1]

            # Save and reload from disk
            panel.vm._conversation.save(str(tmp_path))
            reloaded = MConversation(panel.vm._conversation._filepath)
            panel.vm.load_conversation(reloaded)

            cards_after = [
                panel.messages_layout.itemAt(i).widget()
                for i in range(panel.messages_layout.count())
                if isinstance(panel.messages_layout.itemAt(i).widget(), _MessageCard)
            ]
            ai_card_after = [c for c in cards_after if c._role == "assistant"][-1]
            ai_card_after.content_view.anchorClicked.emit(QUrl("spectroview://graph/3"))
            assert clicked == [1, 3]
        finally:
            panel.vm.shutdown()
            panel.close()
            panel.deleteLater()


class TestPromptCitationGuidance:
    def test_both_tiers_instruct_graph_citations(self, qapp, monkeypatch):
        vm = VMChat()
        try:
            vm.set_dataframes({"df": pd.DataFrame({"X": [1, 2], "Y": [3, 4]})}, "df")
            monkeypatch.setattr("spectroview.ai_features.chat.vm_chat.get_ollama_model_info", lambda m: None)
            vm.set_provider("Ollama")
            vm.set_small_model_mode(False)
            full_prompt = vm._build_system_prompt()
            vm.set_small_model_mode(True)
            small_prompt = vm._build_system_prompt()

            assert "spectroview://graph/" in full_prompt
            assert "spectroview://graph/" in small_prompt
            assert len(small_prompt) < len(full_prompt) * 0.6
        finally:
            vm.shutdown()


class TestMainGraphCitationIntegration:
    def test_click_switches_tab_restores_subwindow_and_handles_missing_graph(
        self, qapp, monkeypatch
    ):
        from shiboken6 import isValid
        import spectroview.main as main_mod

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)

        win = main_mod.Main()
        try:
            win.show()
            qapp.processEvents()
            df = pd.DataFrame({"X": [1.0, 2.0, 3.0], "Y": [10.0, 20.0, 30.0]})
            ws = win.v_graphs_workspace
            ws.vm.dataframes["sample"] = df
            ws.vm.selected_df_name = "sample"

            assert ws.create_plot_from_config(
                "sample", {"df_name": "sample", "x": "X", "y": ["Y"], "plot_style": "line"}
            )
            assert ws.create_plot_from_config(
                "sample", {"df_name": "sample", "x": "X", "y": ["Y"], "plot_style": "scatter"}
            )
            gids = sorted(ws.graph_widgets.keys())
            assert len(gids) == 2
            g1, g2 = gids[0], gids[1]

            _, _, sub1 = ws.graph_widgets[g1]
            _, _, sub2 = ws.graph_widgets[g2]
            sub1.showMinimized()
            ws.mdi_area.setActiveSubWindow(sub2)
            win.tabWidget.setCurrentWidget(win.v_maps_workspace)

            win.open_ai_chat()
            qapp.processEvents()

            win._chat_panel.graph_citation_clicked.emit(g1)
            qapp.processEvents()

            assert win.tabWidget.currentWidget() is ws
            assert sub1.isMinimized() is False
            assert ws.mdi_area.activeSubWindow() is sub1

            # Missing / closed graph handled gracefully with notice banner
            sub1.close()
            qapp.processEvents()
            assert g1 not in ws.graph_widgets

            win._chat_panel.graph_citation_clicked.emit(g1)
            qapp.processEvents()
            assert win._chat_panel.lbl_notice.isHidden() is False
            assert f"Graph #{g1}" in win._chat_panel.lbl_notice.text()
        finally:
            chat_win = getattr(win, "_chat_panel", None)
            if chat_win is not None and isValid(chat_win):
                chat_win.close()
                chat_win.deleteLater()
            if isValid(win):
                win.close()
                win.deleteLater()
            qapp.processEvents()

    def test_citation_click_updates_focus_and_survives_window_reactivation(
        self, qapp, monkeypatch
    ):
        """Clicking a citation while Main is inactive must update Main's focus
        widget to the cited subwindow so async window reactivation cannot revert
        selection back to the previously focused graph."""
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QFocusEvent
        from shiboken6 import isValid
        import spectroview.main as main_mod

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)

        win = main_mod.Main()
        try:
            win.show()
            qapp.processEvents()
            df1 = pd.DataFrame({"X": [1.0, 2.0, 3.0], "Y": [10.0, 20.0, 30.0]})
            df2 = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [5.0, 15.0, 25.0]})
            ws = win.v_graphs_workspace
            ws.vm.dataframes["df1"] = df1
            ws.vm.dataframes["df2"] = df2
            ws.vm._emit_dataframes_list()
            qapp.processEvents()

            assert ws.create_plot_from_config(
                "df1", {"df_name": "df1", "x": "X", "y": ["Y"], "plot_style": "line"}
            )
            assert ws.create_plot_from_config(
                "df2", {"df_name": "df2", "x": "A", "y": ["B"], "plot_style": "scatter"}
            )
            g1, g2 = sorted(ws.graph_widgets.keys())
            _, _, sub1 = ws.graph_widgets[g1]
            gw2, _, sub2 = ws.graph_widgets[g2]

            win.tabWidget.setCurrentWidget(ws)
            qapp.processEvents()
            ws.mdi_area.setActiveSubWindow(sub2)
            gw2.canvas.setFocus()
            qapp.processEvents()

            # Simulate standalone AI Chat holding OS focus while Main is inactive.
            win.open_ai_chat()
            qapp.sendEvent(win, QEvent(QEvent.Type.WindowDeactivate))
            qapp.processEvents()

            # Capture Main's remembered focus widget right before activateWindow()
            # (on Windows, activateWindow() delivers WindowActivate asynchronously).
            orig_activate_window = win.activateWindow
            captured_focus = {}

            def _capture_then_activate():
                captured_focus["widget"] = win.focusWidget()
                orig_activate_window()

            monkeypatch.setattr(win, "activateWindow", _capture_then_activate)

            # First verify with Graphs tab already active and sub2's canvas focused.
            win._chat_panel.graph_citation_clicked.emit(g1)
            qapp.processEvents()

            focus_after = captured_focus.get("widget")
            assert focus_after is not None
            assert focus_after is sub1 or sub1.isAncestorOf(focus_after)

            # Replay the FocusIn Qt sends to the remembered focus widget on reactivation.
            qapp.sendEvent(
                focus_after,
                QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.ActiveWindowFocusReason),
            )
            qapp.processEvents()

            assert ws.mdi_area.activeSubWindow() is sub1
            assert ws.cbb_graph_list.currentData() == g1
            assert (
                ws.mdi_area.subWindowList(ws.mdi_area.WindowOrder.StackingOrder)[-1]
                is sub1
            )

            # Also verify switching from another tab (Maps) with sub1 originally focused.
            win.tabWidget.setCurrentWidget(win.v_maps_workspace)
            qapp.sendEvent(win, QEvent(QEvent.Type.WindowDeactivate))
            qapp.processEvents()

            captured_focus.clear()
            win._chat_panel.graph_citation_clicked.emit(g2)
            qapp.processEvents()

            focus_after_tab = captured_focus.get("widget")
            assert focus_after_tab is not None
            assert focus_after_tab is sub2 or sub2.isAncestorOf(focus_after_tab)

            qapp.sendEvent(
                focus_after_tab,
                QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.ActiveWindowFocusReason),
            )
            qapp.processEvents()

            assert win.tabWidget.currentWidget() is ws
            assert ws.mdi_area.activeSubWindow() is sub2
            assert ws.cbb_graph_list.currentData() == g2
            assert (
                ws.mdi_area.subWindowList(ws.mdi_area.WindowOrder.StackingOrder)[-1]
                is sub2
            )

            # Verify activate_graph explicitly transfers focus to sub1 even when
            # Qt's offscreen QPA updates focusWidget() implicitly during
            # setActiveSubWindow (Win32 does not while Main is inactive).
            focus_calls = []
            orig_set_focus = sub1.setFocus

            def _record_set_focus(*args):
                focus_calls.append(args)
                return orig_set_focus(*args)

            monkeypatch.setattr(sub1, "setFocus", _record_set_focus)
            assert ws.activate_graph(g1) is True
            assert len(focus_calls) >= 1
        finally:
            chat_win = getattr(win, "_chat_panel", None)
            if chat_win is not None and isValid(chat_win):
                chat_win.close()
                chat_win.deleteLater()
            if isValid(win):
                win.close()
                win.deleteLater()
            qapp.processEvents()
