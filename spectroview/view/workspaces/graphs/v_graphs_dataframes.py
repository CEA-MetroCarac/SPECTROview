"""DataFrame management, column/slot selectors, and multi-wafer batch plotting mixin for VWorkspaceGraphs."""

import os

import pandas as pd
from PySide6.QtCore import QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QInputDialog,
    QPushButton,
)

from spectroview.i18n import bind_text, bind_tooltip, set_combo_by_data_or_text, tr, tr_plural
from spectroview.view.components.lists.v_dataframe_table import (
    TableEditPolicy,
    VDataframeDialog,
)


class GraphsDataFramesMixin:
    """Mixin managing DataFrame selection, filtering, inspection, and wafer slot controls."""

    def _on_plot_style_changed(self, plot_style: str):
        """Handle plot style change."""
        if plot_style == 'wafer':
            x_index = self.cbb_x.findText('X')
            y_index = self.cbb_y.findText('Y')

            if x_index >= 0:
                self.cbb_x.setCurrentIndex(x_index)
            if y_index >= 0:
                self.cbb_y.setCurrentIndex(y_index)

    def _on_df_selected(self):
        """Handle DataFrame selection."""
        current_item = self.df_listbox.currentItem()
        if current_item:
            df_name = current_item.text()
            self.vm.select_dataframe(df_name)

    def _on_view_df(self):
        """Open canonical DataFrame in a non-modal Excel-like editor, or source file on Ctrl+Click."""
        current_item = self.df_listbox.currentItem()
        if not current_item:
            self._show_notification(
                tr("Please select a DataFrame to view."), notification_type="warning"
            )
            return

        df_name = current_item.text()
        modifiers = QApplication.keyboardModifiers()

        if modifiers & Qt.ControlModifier:
            if df_name in self.vm.dataframe_sources:
                source_path = self.vm.dataframe_sources[df_name]
                try:
                    file_url = QUrl.fromLocalFile(source_path)
                    if QDesktopServices.openUrl(file_url):
                        self.vm.notify.emit(
                            tr("Opening file: {name}", name=os.path.basename(source_path))
                        )
                    else:
                        self._show_notification(
                            tr("Could not open file: {path}", path=source_path),
                            notification_type="error",
                        )
                except Exception as e:
                    self._show_notification(
                        tr("Could not open file: {path}", path=str(e)),
                        notification_type="error",
                    )
            else:
                self._show_notification(
                    tr("No source file found for '{name}'.", name=df_name),
                    notification_type="warning",
                )
            return

        df = self.vm.get_dataframe(df_name)

        if df is None:
            self._show_notification(
                tr("Selected DataFrame is empty."), notification_type="warning"
            )
            return

        filters = self.v_data_filter.get_filters()
        active_exprs = [
            f["expression"]
            for f in filters
            if f.get("state", False) and str(f.get("expression", "")).strip()
        ]

        existing = self._df_editor_dialogs.get(df_name)
        if existing is not None:
            if active_exprs:
                existing.df_table.set_filter_expressions(active_exprs)
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return existing

        dialog = VDataframeDialog(
            parent=self,
            title=tr("DataFrame: {name}", name=df_name),
            policy=TableEditPolicy.full_edit(),
            allow_plot_columns=True,
            allow_save_subset=True,
            fill_colors=False,
        )

        # Live plot synchronization controls mounted cleanly in dialog toolbar
        cb_auto_refresh = QCheckBox(dialog)
        bind_text(cb_auto_refresh, "Auto-update plots")
        cb_auto_refresh.setChecked(True)
        bind_tooltip(
            cb_auto_refresh,
            "Automatically refresh open graphs linked to this DataFrame after edits",
        )
        btn_refresh_plots = QPushButton(dialog)
        bind_text(btn_refresh_plots, "Refresh Plots")
        bind_tooltip(
            btn_refresh_plots, "Immediately refresh all open graphs using this DataFrame"
        )
        dialog.df_table.toolbar_extra_layout.addWidget(cb_auto_refresh)
        dialog.df_table.toolbar_extra_layout.addWidget(btn_refresh_plots)

        # Parented debounce timer so batch edits trigger one smooth re-render
        refresh_timer = QTimer(dialog)
        refresh_timer.setSingleShot(True)
        refresh_timer.setInterval(150)

        def _do_refresh_plots(name: str = df_name):
            if name not in self.vm.dataframes:
                return
            current_gid = self.cbb_graph_list.currentData()
            self._refresh_graphs_for_dataframe(name)
            if current_gid is not None:
                gm = self.vm.get_graph(current_gid)
                if gm and gm.df_name == name:
                    self._sync_gui_from_graph(gm)

        refresh_timer.timeout.connect(_do_refresh_plots)
        btn_refresh_plots.clicked.connect(_do_refresh_plots)

        def _on_data_edited(*_args, name: str = df_name, dlg: VDataframeDialog = dialog):
            if dlg.df_table.model is None:
                return
            self.vm.update_dataframe(name, dlg.df_table.model._df)
            if cb_auto_refresh.isChecked():
                refresh_timer.start()

        def _on_schema_edited(info: dict, name: str = df_name, dlg: VDataframeDialog = dialog):
            if dlg.df_table.model is None:
                return
            renamed = info.get("renamed") or None
            self.vm.update_dataframe(
                name, dlg.df_table.model._df, renamed_columns=renamed
            )
            if cb_auto_refresh.isChecked():
                refresh_timer.start()

        def _on_plot_columns(cols: list, name: str = df_name):
            if not cols:
                return
            if len(cols) == 1:
                cfg = {"df_name": name, "plot_style": "histogram", "x": cols[0], "y": []}
            else:
                cfg = {
                    "df_name": name,
                    "plot_style": "scatter",
                    "x": cols[0],
                    "y": list(cols[1:]),
                }
            self.create_plot_from_config(name, cfg)

        def _on_save_subset(subset_df: pd.DataFrame, name: str = df_name):
            new_name, ok = QInputDialog.getText(
                dialog,
                tr("Save View as New DataFrame"),
                tr("DataFrame name:"),
                text=f"{name}_view",
            )
            if ok and new_name.strip():
                self.vm.add_dataframe(new_name.strip(), subset_df)

        def _on_closed(_result: int = 0, name: str = df_name):
            refresh_timer.stop()
            dlg_ref = self._df_editor_dialogs.pop(name, None)
            if dlg_ref is not None:
                dlg_ref.deleteLater()

        dialog.df_table.data_modified.connect(_on_data_edited)
        dialog.df_table.schema_modified.connect(_on_schema_edited)
        dialog.df_table.plot_columns_requested.connect(_on_plot_columns)
        dialog.df_table.save_subset_requested.connect(_on_save_subset)
        dialog.finished.connect(_on_closed)

        self._df_editor_dialogs[df_name] = dialog
        dialog.set_dataframe(df)
        if active_exprs:
            dialog.df_table.set_filter_expressions(active_exprs)
        dialog.show()
        return dialog

    def _on_remove_df(self):
        """Remove DataFrame."""
        current_item = self.df_listbox.currentItem()
        if current_item:
            df_name = current_item.text()
            dlg = self._df_editor_dialogs.pop(df_name, None)
            if dlg is not None:
                dlg.close()
                dlg.deleteLater()
            self.vm.remove_dataframe(df_name)

    def _on_save_df(self):
        """Save DataFrame to Excel or CSV."""
        current_item = self.df_listbox.currentItem()
        if current_item:
            df_name = current_item.text()
            self.vm.save_dataframe(df_name)

    def _on_refresh_df(self):
        """Refresh DataFrame from source file."""
        current_item = self.df_listbox.currentItem()
        if not current_item:
            self._show_notification(
                tr("Please select a DataFrame to refresh."), notification_type="warning"
            )
            return

        df_name = current_item.text()

        current_graph_id = None
        current_graph_index = self.cbb_graph_list.currentIndex()
        if current_graph_index >= 0:
            current_graph_id = self.cbb_graph_list.currentData()

        success = self.vm.refresh_dataframe(df_name)

        if success:
            open_dlg = self._df_editor_dialogs.get(df_name)
            if open_dlg is not None:
                open_dlg.set_dataframe(self.vm.get_dataframe(df_name), preserve_view_state=True)
            updated_count, failed_graphs = self._refresh_graphs_for_dataframe(df_name)

            if current_graph_id:
                graph_model = self.vm.get_graph(current_graph_id)
                if graph_model and graph_model.df_name == df_name:
                    self._sync_gui_from_graph(graph_model)

            if failed_graphs:
                failed_ids = ", ".join(f"#{gid}" for gid, _ in failed_graphs)
                self._show_notification(
                    tr_plural(
                        "DataFrame '{name}' refreshed, but {count} graph could not be updated ({ids}).",
                        "DataFrame '{name}' refreshed, but {count} graphs could not be updated ({ids}).",
                        len(failed_graphs),
                        name=df_name,
                        ids=failed_ids,
                    ),
                    notification_type="warning",
                )
            elif updated_count > 0:
                self.vm.notify.emit(
                    tr_plural(
                        "DataFrame '{name}' refreshed successfully ({count} graph updated)",
                        "DataFrame '{name}' refreshed successfully ({count} graphs updated)",
                        updated_count,
                        name=df_name,
                    )
                )
            else:
                self.vm.notify.emit(
                    tr("DataFrame '{name}' refreshed successfully", name=df_name)
                )
        else:
            self._show_notification(
                tr(
                    "Could not refresh DataFrame '{name}'. Source file may not exist or be accessible.",
                    name=df_name,
                ),
                notification_type="warning",
            )

    def _on_apply_filters(self):
        """Apply filters."""
        if not self.vm.selected_df_name:
            return

        filters = self.v_data_filter.get_filters()
        self.vm.apply_filters(self.vm.selected_df_name, filters)

    def _update_df_list(self, df_names: list):
        """Update DataFrame list from ViewModel."""
        self.df_listbox.blockSignals(True)

        current_selection = self.df_listbox.currentItem()
        selected_name = current_selection.text() if current_selection else None

        self.df_listbox.clear()
        self._has_df_placeholder = False

        for name in df_names:
            self.df_listbox.addItem(name)

        if selected_name:
            items = self.df_listbox.findItems(selected_name, Qt.MatchExactly)
            if items:
                self.df_listbox.setCurrentItem(items[0])
        elif df_names:
            self.df_listbox.setCurrentRow(0)

        self.df_listbox.blockSignals(False)

        self._on_df_selected()

        if len(df_names) == 0:
            self._update_df_placeholder()

    def _update_column_combos(self, columns: list):
        """Update column comboboxes."""
        self.cbb_x.clear()
        self.cbb_y.clear()
        self.cbb_z.clear()
        self.cbb_y2.clear()
        self.cbb_y3.clear()
        self.cbb_x2.clear()

        self.cbb_x.addItems(columns)
        self.cbb_y.addItems(columns)
        self.cbb_z.addItem(tr("None"), "None")
        self.cbb_z.addItems(columns)

        self.cbb_y2.addItem(tr("None"), "None")
        self.cbb_y2.addItems(columns)
        self.cbb_y3.addItem(tr("None"), "None")
        self.cbb_y3.addItems(columns)
        self.cbb_x2.addItem(tr("None"), "None")
        self.cbb_x2.addItems(columns)

        self.v_data_filter.update_column_list(columns)

    def _update_slot_selector(self, columns: list):
        """Update slot selector."""
        saved_states = {}
        for cb in self.slot_checkboxes:
            saved_states[cb.text()] = cb.isChecked()

        for cb in self.slot_checkboxes:
            cb.deleteLater()
        self.slot_checkboxes.clear()

        while self.slot_grid_layout.count():
            item = self.slot_grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self.vm.selected_df_name:
            self.slot_selector_widget.setVisible(False)
            self.btn_add_multi_wafer.setVisible(False)
            return

        if not self.vm.has_slot_column(self.vm.selected_df_name):
            self.slot_selector_widget.setVisible(False)
            self.btn_add_multi_wafer.setVisible(False)
            return

        unique_slots = self.vm.get_unique_slots(self.vm.selected_df_name)

        if not unique_slots:
            self.slot_selector_widget.setVisible(False)
            self.btn_add_multi_wafer.setVisible(False)
            return

        self.slot_selector_widget.setVisible(True)
        self.select_all_checkbox.setVisible(True)
        self.btn_add_multi_wafer.setVisible(True)

        row, col = 0, 0
        for slot in unique_slots:
            cb = QCheckBox(str(slot))
            slot_str = str(slot)
            cb.setChecked(saved_states.get(slot_str, False))
            cb.stateChanged.connect(self._on_slot_checkbox_changed)
            self.slot_grid_layout.addWidget(cb, row, col)
            self.slot_checkboxes.append(cb)

            col += 1
            if col >= 8:
                col = 0
                row += 1

    def _on_select_all_slots(self, state):
        """Toggle all slots."""
        checked = bool(state)
        for cb in self.slot_checkboxes:
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)

    def _on_slot_checkbox_changed(self):
        """Update select all checkbox."""
        all_checked = all(cb.isChecked() for cb in self.slot_checkboxes)
        self.select_all_checkbox.blockSignals(True)
        self.select_all_checkbox.setChecked(all_checked)
        self.select_all_checkbox.blockSignals(False)

    def _on_plot_multi_wafer(self):
        """Create multi-wafer plots."""
        current_filters = self.v_data_filter.get_filters()

        checked_slots = [int(float(cb.text())) for cb in self.slot_checkboxes if cb.isChecked()]

        if not checked_slots:
            self._show_notification(
                tr("Please select at least one slot."), notification_type="warning"
            )
            return

        if not self._validate_plot_request():
            return

        self.vm.begin_undo_batch()
        try:
            set_combo_by_data_or_text(self.cbb_plot_style, 'wafer')

            plot_config = self._collect_plot_config(include_labels=False)
            plot_config['plot_style'] = 'wafer'
            self._apply_default_style_to_config(plot_config)

            created_graphs = self.vm.create_multi_wafer_graphs(
                self.vm.selected_df_name,
                checked_slots,
                plot_config,
                current_filters
            )

            successfully_created = 0
            for graph_model in created_graphs:
                filtered_df = self.vm.apply_filters(self.vm.selected_df_name, graph_model.filters)

                def _on_render_error(e, graph_model=graph_model):
                    slot_expr = graph_model.filters[-1].get('expression', 'unknown') if graph_model.filters else 'unknown'
                    self._show_notification(
                        tr(
                            "Error rendering plot for {expr}: {error}",
                            expr=slot_expr,
                            error=str(e),
                        ),
                        notification_type="warning",
                    )

                if self._build_graph_widget(graph_model, filtered_df, _on_render_error) is None:
                    continue
                successfully_created += 1

            self._update_graph_list(self.vm.get_graph_ids())

            if successfully_created > 0:
                self.vm.notify.emit(
                    tr_plural(
                        "Created {count} wafer plot",
                        "Created {count} wafer plots",
                        successfully_created,
                    )
                )
        finally:
            self.vm.end_undo_batch()
