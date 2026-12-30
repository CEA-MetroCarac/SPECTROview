from spectroview.ai_features.chat.m_conversation_store import MConversationStore
from spectroview.ai_features.chat.v_history_dialog import VHistoryDialog, _ConversationItemWidget


def test_v_history_dialog_render_and_filter(tmp_path, qapp):
    store = MConversationStore(str(tmp_path))
    c1 = store.create_conversation()
    c1.rename("First conversation")
    c1.add_message("user", "Hello there")
    c1.save(str(tmp_path))

    c2 = store.create_conversation()
    c2.rename("Second conversation")
    c2.set_pinned(True)
    c2.add_message("user", "Pinned topic")
    c2.save(str(tmp_path))

    dlg = VHistoryDialog(store)
    dlg.show()

    # List should contain section headers ("PINNED", "TODAY") plus 2 items
    assert dlg.list_widget.count() >= 2
    assert dlg.btn_delete_all.isEnabled()

    # Verify item and header size hints to prevent vertical clipping regressions
    for i in range(dlg.list_widget.count()):
        item = dlg.list_widget.item(i)
        w = dlg.list_widget.itemWidget(item)
        if isinstance(w, _ConversationItemWidget):
            assert item.sizeHint().height() >= 48
        else:
            # Section header
            assert item.sizeHint().height() >= 28

    # Filter by search
    dlg.search_input.setText("Second")
    # Only Second should be displayed
    item_widgets = [
        dlg.list_widget.itemWidget(dlg.list_widget.item(i))
        for i in range(dlg.list_widget.count())
    ]
    conv_widgets = [w for w in item_widgets if isinstance(w, _ConversationItemWidget)]
    assert len(conv_widgets) == 1
    assert conv_widgets[0].title == "Second conversation"
    assert conv_widgets[0].pinned is True

    # Clear filter
    dlg.search_input.setText("")
    conv_widgets = [
        dlg.list_widget.itemWidget(dlg.list_widget.item(i))
        for i in range(dlg.list_widget.count())
        if isinstance(dlg.list_widget.itemWidget(dlg.list_widget.item(i)), _ConversationItemWidget)
    ]
    assert len(conv_widgets) == 2
    dlg.close()


def test_v_history_dialog_pin_persists_across_reopen_and_delete_all(tmp_path, qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    store = MConversationStore(str(tmp_path))
    c1 = store.create_conversation()
    c1.rename("Unpinned chat")
    c1.add_message("user", "Normal question")
    c1.save(str(tmp_path))

    c2 = store.create_conversation()
    c2.rename("Important chat")
    c2.add_message("user", "Keep this thread")
    c2.save(str(tmp_path))

    dlg = VHistoryDialog(store)
    events = []
    dlg.conversation_pinned_changed.connect(lambda cid, pinned: events.append((cid, pinned)))
    dlg.show()

    # Click the pin button on c2
    target_widget = next(
        dlg.list_widget.itemWidget(dlg.list_widget.item(i))
        for i in range(dlg.list_widget.count())
        if isinstance(dlg.list_widget.itemWidget(dlg.list_widget.item(i)), _ConversationItemWidget)
        and dlg.list_widget.itemWidget(dlg.list_widget.item(i)).conv_id == c2.id
    )
    target_widget.btn_pin.click()
    assert events == [(c2.id, True)]
    dlg.close()

    # Reopen a brand new store and dialog — pin must persist on disk
    reopened_store = MConversationStore(str(tmp_path))
    dlg2 = VHistoryDialog(reopened_store)
    dlg2.show()
    widgets2 = [
        dlg2.list_widget.itemWidget(dlg2.list_widget.item(i))
        for i in range(dlg2.list_widget.count())
        if isinstance(dlg2.list_widget.itemWidget(dlg2.list_widget.item(i)), _ConversationItemWidget)
    ]
    by_id = {w.conv_id: w for w in widgets2}
    assert by_id[c2.id].pinned is True
    assert by_id[c1.id].pinned is False
    # Pinned conversation must appear first in the list
    assert widgets2[0].conv_id == c2.id

    # Delete All keeps pinned conversations
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.Yes)
    dlg2.btn_delete_all.click()
    assert reopened_store.get_summary(c2.id) is not None
    assert reopened_store.get_summary(c1.id) is None
    assert dlg2.btn_delete_all.isEnabled() is False
    dlg2.close()


def test_active_conversation_pin_rename_delete_stay_in_sync(tmp_path, qapp, monkeypatch):
    from spectroview.ai_features.chat.v_chat_panel import VChatPanel
    from spectroview.model.m_settings import MSettings

    settings = MSettings()
    monkeypatch.setattr(MSettings, "get_history_folder", lambda self: str(tmp_path))
    monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)

    panel = VChatPanel()
    try:
        # Start an active conversation with messages and save it
        panel.vm._conversation.add_message("user", "Analyze wafer 4")
        panel.vm._conversation.add_message("assistant", "Done analyzing.")
        panel.vm.save_active_conversation()
        active_id = panel.vm._conversation.id

        # Simulate opening History dialog and pinning the active conversation
        panel.vm.refresh_history_store()
        dlg = VHistoryDialog(panel.vm.conversation_store, panel)
        dlg.conversation_pinned_changed.connect(panel.vm.sync_conversation_pinned)
        dlg.conversation_renamed.connect(panel.vm.sync_conversation_renamed)
        dlg.conversation_deleted.connect(panel.vm.sync_conversation_deleted)

        dlg._on_pin(active_id)
        assert panel.vm._conversation.pinned is True
        dlg.close()

        # Sending another message and calling new_conversation must NOT revert pinned to False
        panel.vm._conversation.add_message("user", "Follow-up question")
        panel.vm.save_active_conversation()
        panel.vm.new_conversation()

        fresh = MConversationStore(str(tmp_path))
        assert fresh.get_summary(active_id).pinned is True

        # Re-open the pinned conversation, unpin via history, save again
        reloaded = fresh.load_conversation(active_id)
        panel.vm.load_conversation(reloaded)
        assert panel.vm._conversation.pinned is True

        panel.vm.refresh_history_store()
        dlg2 = VHistoryDialog(panel.vm.conversation_store, panel)
        dlg2.conversation_pinned_changed.connect(panel.vm.sync_conversation_pinned)
        dlg2._on_pin(active_id)
        assert panel.vm._conversation.pinned is False
        dlg2.close()

        panel.vm._conversation.add_message("user", "One more message")
        panel.vm.save_active_conversation()
        assert MConversationStore(str(tmp_path)).get_summary(active_id).pinned is False

        # Deleting the active conversation must NOT resurrect its file on next new_conversation()
        panel.vm.refresh_history_store()
        dlg3 = VHistoryDialog(panel.vm.conversation_store, panel)
        dlg3.conversation_deleted.connect(panel.vm.sync_conversation_deleted)
        assert panel.vm.conversation_store.delete_conversation(active_id) is True
        dlg3.conversation_deleted.emit(active_id)
        dlg3.close()

        assert panel.vm._conversation.id != active_id
        assert panel.vm.message_count == 0
        panel.vm.new_conversation()
        assert MConversationStore(str(tmp_path)).get_summary(active_id) is None
    finally:
        panel.vm.shutdown()
        panel.close()
        _ = settings

