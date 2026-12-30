"""
Tests for MConversation -> LLM message conversion.

The bug under test (B1): capping the context window with a plain
``messages[-N:]`` slice can cut between an assistant message carrying
``tool_calls`` and the ``role="tool"`` message answering it. Providers
reject that orphan pair. The cap is only active in small-model mode
(``max_context_messages_small: 6``), so it hit exactly the local models
least able to recover from an API error.
"""
from spectroview.ai_features.chat.m_conversation import MConversation


def _conversation_with_tool_turn() -> MConversation:
    """user, assistant(tool_calls), tool, assistant, user, assistant, user."""
    conv = MConversation()
    conv.add_message("user", "plot it")
    conv.add_message("assistant", "", tool_calls=[
        {"id": "c1", "type": "function",
         "function": {"name": "plot_graph", "arguments": "{}"}}])
    conv.add_message("tool", "Plot command sent to UI successfully.",
                     is_hidden=True, tool_call_id="c1")
    conv.add_message("assistant", "Done.")
    conv.add_message("user", "and another")
    conv.add_message("assistant", "Sure.")
    conv.add_message("user", "thanks")
    return conv


class TestContextWindow:
    def test_no_cap_returns_every_message(self):
        conv = _conversation_with_tool_turn()
        assert len(conv.to_llm_messages(None)) == 7

    def test_window_never_starts_on_an_orphan_tool_result(self):
        conv = _conversation_with_tool_turn()
        # A raw [-5:] slice would start at the "tool" message, orphaning it.
        msgs = conv.to_llm_messages(5)
        assert msgs[0]["role"] != "tool"

    def test_widened_window_keeps_the_parent_tool_calls_message(self):
        conv = _conversation_with_tool_turn()
        msgs = conv.to_llm_messages(5)
        first = msgs[0]
        assert first["role"] == "assistant"
        assert first["tool_calls"][0]["id"] == "c1"
        # ...and the tool result it belongs to is still right behind it.
        assert msgs[1]["role"] == "tool"
        assert msgs[1]["tool_call_id"] == "c1"

    def test_every_tool_message_has_a_preceding_tool_calls_message(self):
        conv = _conversation_with_tool_turn()
        for cap in range(1, 9):
            msgs = conv.to_llm_messages(cap)
            for i, msg in enumerate(msgs):
                if msg["role"] == "tool":
                    assert i > 0, f"orphan tool message at cap={cap}"
                    assert "tool_calls" in msgs[i - 1] or msgs[i - 1]["role"] == "tool", (
                        f"tool message not preceded by its tool_calls at cap={cap}"
                    )

    def test_cap_still_limits_ordinary_history(self):
        conv = MConversation()
        for i in range(10):
            conv.add_message("user" if i % 2 == 0 else "assistant", f"m{i}")
        msgs = conv.to_llm_messages(4)
        assert len(msgs) == 4
        assert msgs[-1]["content"] == "m9"


class TestToolCallMessageShape:
    """Gemini's OpenAI-compatibility endpoint 400s on an assistant message
    that carries tool_calls *and* an empty-string content. OpenAI and DeepSeek
    accept it, so the failure looked provider-specific and only appeared from
    the second turn on — the first request has no assistant message yet.
    """

    def _tool_turn(self, text=""):
        conv = MConversation()
        conv.add_message("user", "plot it")
        conv.add_message("assistant", text, tool_calls=[
            {"id": "c1", "type": "function",
             "function": {"name": "plot_graph", "arguments": "{}"}}])
        conv.add_message("tool", "ok", is_hidden=True, tool_call_id="c1")
        return conv.to_llm_messages(None)

    def test_empty_content_is_omitted_not_sent_as_blank(self):
        assistant = self._tool_turn()[1]
        assert "content" not in assistant
        assert assistant["tool_calls"][0]["id"] == "c1"

    def test_real_content_alongside_tool_calls_is_kept(self):
        assistant = self._tool_turn("Plotting that now.")[1]
        assert assistant["content"] == "Plotting that now."

    def test_ordinary_assistant_message_still_carries_content(self):
        conv = MConversation()
        conv.add_message("assistant", "Here you go.")
        assert conv.to_llm_messages(None)[0]["content"] == "Here you go."

    def test_tool_result_keeps_its_content_and_id(self):
        tool_msg = self._tool_turn()[2]
        assert tool_msg["content"] == "ok"
        assert tool_msg["tool_call_id"] == "c1"


class TestConversationPinningAndHistory:
    def test_pinned_round_trip_and_summary(self, tmp_path):
        from spectroview.ai_features.chat.m_conversation_store import MConversationStore

        store = MConversationStore(str(tmp_path))
        conv1 = store.create_conversation()
        conv1.add_message("user", "Hello world")
        conv1.save(str(tmp_path))

        conv2 = store.create_conversation()
        conv2.add_message("user", "Important analysis")
        conv2.save(str(tmp_path))

        # Initially unpinned
        store.scan_folder()
        assert not store.get_summary(conv1.id).pinned
        assert not store.get_summary(conv2.id).pinned

        # Pin conv2
        store.set_pinned(conv2.id, True)
        summaries = store.list_conversations()
        assert summaries[0].id == conv2.id
        assert summaries[0].pinned is True
        assert summaries[1].pinned is False

        # Reload from disk
        reloaded_conv2 = store.load_conversation(conv2.id)
        assert reloaded_conv2.pinned is True

        # Test delete_all with keep_pinned=True
        store.delete_all(keep_pinned=True)
        assert store.get_summary(conv2.id) is not None
        assert store.get_summary(conv1.id) is None

    def test_pin_persists_across_fresh_store_and_deduplicates_files(self, tmp_path):
        import json
        import os
        import time
        from spectroview.ai_features.chat.m_conversation_store import MConversationStore

        store = MConversationStore(str(tmp_path))
        conv = store.create_conversation()
        conv.add_message("user", "MoS2 wafer mapping")
        conv.save(str(tmp_path))
        old_path = conv._filepath

        # Create a stale duplicate file with the same ID and unpinned state
        stale_path = tmp_path / f"stale_copy_{conv.id}.json"
        stale_data = json.loads(open(old_path, "r", encoding="utf-8").read())
        stale_data["pinned"] = False
        stale_data["modified_at"] = "2020-01-01T00:00:00"
        stale_path.write_text(json.dumps(stale_data), encoding="utf-8")
        os.utime(stale_path, (time.time() - 3600, time.time() - 3600))

        # Pin via store — should atomically save pinned=True and clean duplicate files
        assert store.set_pinned(conv.id, True) is True
        remaining = list(tmp_path.glob(f"*_{conv.id}.json"))
        assert len(remaining) == 1

        # Fresh store instance (simulating app restart / reopening history dialog)
        reopened_store = MConversationStore(str(tmp_path))
        summary = reopened_store.get_summary(conv.id)
        assert summary is not None
        assert summary.pinned is True

        # Unpin persists too
        assert reopened_store.set_pinned(conv.id, False) is True
        reopened_store2 = MConversationStore(str(tmp_path))
        assert reopened_store2.get_summary(conv.id).pinned is False

    def test_set_pinned_returns_false_and_keeps_index_when_save_fails(self, tmp_path, monkeypatch):
        from spectroview.ai_features.chat.m_conversation_store import MConversationStore

        store = MConversationStore(str(tmp_path))
        conv = store.create_conversation()
        conv.add_message("user", "Save failure case")
        conv.save(str(tmp_path))

        monkeypatch.setattr(MConversation, "save", lambda self, folder=None, *, force=False: False)
        assert store.set_pinned(conv.id, True) is False
        assert store.get_summary(conv.id).pinned is False

    def test_scan_folder_prefers_newest_file_for_duplicate_id(self, tmp_path):
        import json
        from spectroview.ai_features.chat.m_conversation_store import MConversationStore

        conv = MConversation()
        conv.add_message("user", "Duplicate test")
        older = tmp_path / f"a_older_{conv.id}.json"
        newer = tmp_path / f"z_newer_{conv.id}.json"
        base = {
            "id": conv.id,
            "title": conv.title,
            "created_at": "2026-01-01T10:00:00",
            "messages": conv.messages,
        }
        older.write_text(json.dumps({**base, "pinned": False, "modified_at": "2026-01-01T10:00:00"}), encoding="utf-8")
        newer.write_text(json.dumps({**base, "pinned": True, "modified_at": "2026-01-02T10:00:00"}), encoding="utf-8")

        store = MConversationStore(str(tmp_path))
        assert store.get_summary(conv.id).pinned is True



class TestReplyContext:
    def test_reply_prefix_is_injected(self):
        conv = MConversation()
        conv.add_message("user", "hello")
        conv.add_message("assistant", "hi there")
        conv.add_message("user", "explain", reply_to_index=1)
        msgs = conv.to_llm_messages(None)
        assert msgs[-1]["content"].startswith('[Replying to AI message: "hi there"]')

    def test_error_messages_are_excluded(self):
        conv = MConversation()
        conv.add_message("user", "hello")
        conv.add_message("error", "Ollama not reachable")
        assert [m["role"] for m in conv.to_llm_messages(None)] == ["user"]


class TestOldToolTurnCompaction:
    def test_compacts_older_bulky_tool_outputs_without_mutating_history(self):
        import json

        conv = MConversation()
        conv.add_message("user", "fit and plot")

        bulky_payload = json.dumps({
            "ok": True,
            "result": {
                "r2_summary": {"median": 0.97},
                "fit_quality": {"converged_count": 196},
                "rows_preview": [{"Filename": f"w{i}", "x0_A1g": 414.5} for i in range(50)],
                "x": [float(i) for i in range(200)],
                "y": [float(i) * 10.0 for i in range(200)],
            },
        })
        assert len(bulky_payload) > 1800

        for idx in range(1, 4):
            conv.add_message("assistant", f"step {idx}", tool_calls=[
                {"id": f"c{idx}", "type": "function",
                 "function": {"name": "get_spectrum", "arguments": "{}"}}
            ])
            conv.add_message("tool", bulky_payload, is_hidden=True, tool_call_id=f"c{idx}")

        msgs = conv.to_llm_messages(None, keep_recent_tool_turns=2)
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        assert len(tool_msgs) == 3

        # Oldest tool turn compacted while keeping summaries
        old = json.loads(tool_msgs[0]["content"])
        assert old["result"]["r2_summary"] == {"median": 0.97}
        assert "omitted from older turn: 50 items" in old["result"]["rows_preview"]
        assert "omitted from older turn: 200 items" in old["result"]["x"]
        assert "omitted from older turn: 200 items" in old["result"]["y"]

        # Most recent 2 tool turns preserved verbatim
        assert tool_msgs[1]["content"] == bulky_payload
        assert tool_msgs[2]["content"] == bulky_payload

        # Underlying stored conversation (saved to disk) remains lossless
        raw_tools = [m for m in conv.messages if m["role"] == "tool"]
        assert raw_tools[0]["content"] == bulky_payload


class TestToolExecutionMetadataPersistence:
    def test_metadata_saved_to_disk_and_excluded_from_llm_messages(self, tmp_path):
        conv = MConversation()
        conv.add_message("user", "fit it")
        conv.add_message(
            "assistant",
            "Running fit",
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "run_fit", "arguments": "{}"}}
            ],
        )
        conv.add_message(
            "tool",
            '{"ok": false, "error": "no peaks"}',
            is_hidden=True,
            tool_call_id="c1",
            tool_name="run_fit",
            duration_ms=275,
            is_error=True,
        )
        conv.save(str(tmp_path))

        reloaded = MConversation(conv._filepath)
        stored_tool = reloaded.messages[-1]
        assert stored_tool["tool_name"] == "run_fit"
        assert stored_tool["duration_ms"] == 275
        assert stored_tool["is_error"] is True

        llm_tool = reloaded.to_llm_messages(None)[-1]
        assert llm_tool["role"] == "tool"
        assert "tool_name" not in llm_tool
        assert "duration_ms" not in llm_tool
        assert "is_error" not in llm_tool
