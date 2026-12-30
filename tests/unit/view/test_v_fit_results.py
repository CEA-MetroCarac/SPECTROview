"""Tests for VFitResults' fit-results decimals control (Fit Results tab)."""
from spectroview.view.components.lower_tabs import VFitResults


class TestFitResultsDecimals:
    def test_decimals_spinbox_defaults_to_3(self, qapp):
        w = VFitResults()
        assert w.spin_results_decimals.value() == 3

    def test_decimals_spinbox_emits_signal(self, qapp):
        w = VFitResults()
        received = []
        w.results_decimals_changed.connect(received.append)
        w.spin_results_decimals.setValue(5)
        assert received == [5]

    def test_collect_and_save_button_colors_persist_across_themes(self, qapp):
        from spectroview.model.m_settings import MSettings
        from spectroview.view.theme import ThemeManager

        orig_qss = qapp.styleSheet()
        tm = ThemeManager(MSettings())
        orig_theme = tm.current_theme
        w = VFitResults()
        try:
            assert w.btn_collect.property("variant") == "primary"
            assert "#1565C0" in w.btn_collect.styleSheet()
            assert not w.btn_collect.icon().isNull()

            assert w.btn_save.property("variant") == "success"
            assert "#2E7D32" in w.btn_save.styleSheet()
            assert not w.btn_save.icon().isNull()

            for theme_name in ("dark", "gray", "light", "classic_dark"):
                tm.apply(theme_name)
                w.apply_theme(theme_name)

                assert w.btn_collect.property("variant") == "primary", theme_name
                assert "#1565C0" in w.btn_collect.styleSheet(), theme_name
                assert not w.btn_collect.icon().isNull(), theme_name

                assert w.btn_save.property("variant") == "success", theme_name
                assert "#2E7D32" in w.btn_save.styleSheet(), theme_name
                assert not w.btn_save.icon().isNull(), theme_name
        finally:
            w.close()
            w.deleteLater()
            tm.apply(orig_theme)
            qapp.setStyleSheet(orig_qss)
            qapp.processEvents()

    def test_collect_and_save_buttons_share_row_and_compact_height(self, qapp):
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QHBoxLayout

        w = VFitResults()
        try:
            parent_layout = w.btn_collect.parentWidget().layout()
            found_row = None
            for i in range(parent_layout.count()):
                item = parent_layout.itemAt(i)
                sub = item.layout()
                if isinstance(sub, QHBoxLayout) and sub.indexOf(w.btn_collect) >= 0:
                    found_row = sub
                    break

            assert found_row is not None
            assert found_row.indexOf(w.btn_save) >= 0
            assert found_row.indexOf(w.btn_collect) < found_row.indexOf(w.btn_save)
            assert w.btn_collect.minimumHeight() == 32
            assert w.btn_save.minimumHeight() == 32
            assert w.btn_collect.iconSize() == QSize(16, 16)
            assert w.btn_save.iconSize() == QSize(16, 16)
        finally:
            w.close()
            w.deleteLater()
            qapp.processEvents()
