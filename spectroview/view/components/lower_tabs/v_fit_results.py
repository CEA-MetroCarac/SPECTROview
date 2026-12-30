# spectroview/view/components/lower_tabs/v_fit_results.py

from PySide6.QtCore import QSize, QStringListModel, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QCompleter,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import bind_placeholder, bind_text, bind_tooltip, tr
from spectroview.view.components.common.customized_widgets import ExpressionLineEdit
from spectroview.view.components.lists.v_dataframe_table import (
    TableEditPolicy,
    VDataframeTable,
)
from spectroview.view.theme import Icons, current_tokens


class VFitResults(QWidget):
    """View for Fit Results tab - displays collected fit results in a table."""

    # ───── View → ViewModel signals ─────
    collect_results_requested = Signal()
    split_fname_requested = Signal()
    add_column_requested = Signal(str, int)  # (column_name, part_index)
    compute_column_requested = Signal(str, str)  # (column_name, expression)
    save_results_requested = Signal()
    send_to_viz_requested = Signal(str, bool)  # (dataframe_name, force_replace)
    results_decimals_changed = Signal(int)  # decimals for the collected results table
    fit_results_modified = Signal(object)  # updated pd.DataFrame after direct edit
    locate_spectra_requested = Signal(list)  # source row indices
    plot_columns_requested = Signal(list)  # selected column names

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # Left panel - Controls
        left_panel = QWidget()
        left_panel.setMinimumWidth(360)
        left_panel.setMaximumWidth(450)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # Row 0: Fit-results decimal precision (label + spinbox on one line)
        decimals_layout = QHBoxLayout()
        lbl_decimals = QLabel()
        bind_text(lbl_decimals, "Fit results decimals:")
        decimals_layout.addWidget(lbl_decimals)
        self.spin_results_decimals = QSpinBox()
        self.spin_results_decimals.setRange(0, 8)
        self.spin_results_decimals.setValue(3)
        self.spin_results_decimals.setFixedWidth(60)
        bind_tooltip(
            self.spin_results_decimals,
            "Number of decimal places for values (x0, ampli, fwhm, area, R2, "
            "computed columns) in the results table. Re-collect / recompute to apply.",
        )
        self.spin_results_decimals.valueChanged.connect(self.results_decimals_changed.emit)
        decimals_layout.addWidget(self.spin_results_decimals)
        decimals_layout.addStretch()
        left_layout.addLayout(decimals_layout)

        # Row 1: Collect & Save Fit Results buttons on one compact row
        primary_actions_layout = QHBoxLayout()
        primary_actions_layout.setSpacing(6)

        self.btn_collect = QPushButton()
        bind_text(self.btn_collect, "Collect Fit Results")
        self.btn_collect.setIcon(Icons.get("collect"))
        self.btn_collect.setIconSize(QSize(16, 16))
        self.btn_collect.setMinimumHeight(32)
        bind_tooltip(
            self.btn_collect,
            "Collect fit parameters from all fitted spectra into the results table.",
        )
        self.btn_collect.clicked.connect(self._on_collect_clicked)

        self.btn_save = QPushButton()
        bind_text(self.btn_save, "Save Fit Results")
        bind_tooltip(self.btn_save, "Save fit results to Excel file")
        self.btn_save.setIcon(Icons.save())
        self.btn_save.setIconSize(QSize(16, 16))
        self.btn_save.setMinimumHeight(32)
        self.btn_save.clicked.connect(self.save_results_requested.emit)

        primary_actions_layout.addWidget(self.btn_collect, 1)
        primary_actions_layout.addWidget(self.btn_save, 1)
        left_layout.addLayout(primary_actions_layout)

        # Row 2: Split filename controls
        lbl_split = QLabel()
        bind_text(lbl_split, "Split the filename of spectra:")
        left_layout.addWidget(lbl_split)

        split_layout = QHBoxLayout()

        self.btn_split = QPushButton()
        bind_text(self.btn_split, "Split")
        self.btn_split.setIcon(Icons.cut())
        self.btn_split.setMinimumWidth(68)
        bind_tooltip(
            self.btn_split,
            "Split spectrum filenames by underscore ('_') into selectable parts.",
        )
        self.btn_split.clicked.connect(self.split_fname_requested.emit)

        self.cbb_split_fname = QComboBox()
        self.cbb_split_fname.setMinimumWidth(100)

        self.ent_col_name = QLineEdit()
        bind_placeholder(self.ent_col_name, "Column name")
        self.ent_col_name.setMinimumWidth(90)

        self.btn_add = QPushButton()
        bind_text(self.btn_add, "Add")
        self.btn_add.setIcon(Icons.plus())
        self.btn_add.setMinimumWidth(68)
        bind_tooltip(
            self.btn_add,
            "Add the selected filename part as a new column in the fit results table.",
        )
        self.btn_add.clicked.connect(self._on_add_column)

        split_layout.addWidget(self.btn_split)
        split_layout.addWidget(self.cbb_split_fname)
        split_layout.addWidget(self.ent_col_name)
        split_layout.addWidget(self.btn_add)

        left_layout.addLayout(split_layout)

        # Row 3: Computed column from expression
        lbl_compute = QLabel()
        bind_text(lbl_compute, "Add computed column from expression:")
        left_layout.addWidget(lbl_compute)

        compute_layout = QHBoxLayout()

        self.ent_compute_col_name = QLineEdit()
        bind_placeholder(self.ent_compute_col_name, "New Column Name")
        self.ent_compute_col_name.setMinimumWidth(60)

        # Use custom ExpressionLineEdit for smart autocomplete
        self.ent_compute_expression = ExpressionLineEdit()
        bind_placeholder(self.ent_compute_expression, "e.g., column1 - column2 * 2")
        self.ent_compute_expression.setMinimumWidth(120)

        # Add autocomplete for column names
        self.completer = QCompleter()
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setCompletionMode(QCompleter.PopupCompletion)
        self.ent_compute_expression.setCompleter(self.completer)

        self.btn_compute = QPushButton()
        bind_text(self.btn_compute, "Compute && Add")
        self.btn_compute.setIcon(Icons.calc())
        self.btn_compute.setMinimumWidth(130)
        bind_tooltip(
            self.btn_compute,
            "Compute a new column from the expression and add it to the fit results table.",
        )
        self.btn_compute.clicked.connect(self._on_compute_column)

        compute_layout.addWidget(self.ent_compute_col_name)
        compute_layout.addWidget(self.ent_compute_expression)
        compute_layout.addWidget(self.btn_compute)

        left_layout.addLayout(compute_layout)

        # Row 4: Send to visualization
        lbl_send = QLabel()
        bind_text(lbl_send, "Send fit results to Graphs Workspace for visualization:")
        left_layout.addWidget(lbl_send)

        send_layout = QHBoxLayout()

        self.ent_send_df_to_viz = QLineEdit()
        bind_placeholder(self.ent_send_df_to_viz, "DataFrame name")
        self.ent_send_df_to_viz.setText("best_fit_results")

        self.btn_send = QPushButton()
        bind_text(self.btn_send, "Send to Graphs")
        self.btn_send.setIcon(Icons.send())
        self.btn_send.setMinimumWidth(130)
        bind_tooltip(
            self.btn_send,
            "Send fit results DataFrame to the Graphs Workspace for visualization.\n"
            "Hold Ctrl to force-replace an existing DataFrame with the same name.",
        )
        self.btn_send.clicked.connect(self._on_send_to_viz)

        send_layout.addWidget(self.ent_send_df_to_viz)
        send_layout.addWidget(self.btn_send)

        left_layout.addLayout(send_layout)

        # Keep controls neatly top-aligned
        left_layout.addStretch()

        # Right panel - Results table
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(3, 0, 0, 0)

        # VDataframeTable (virtualized table with schema-protected editing & live stats)
        self.df_table = VDataframeTable(
            right_layout,
            parent=right_panel,
            policy=TableEditPolicy.fit_results(),
            show_toolbar=False,
            show_status_bar=True,
            allow_locate_rows=True,
            allow_plot_columns=True,
        )
        self.df_table.data_modified.connect(self._on_table_edited)
        self.df_table.schema_modified.connect(self._on_table_schema_changed)
        self.df_table.dataframe_replaced.connect(self._on_table_edited)
        self.df_table.locate_rows_requested.connect(self.locate_spectra_requested.emit)
        self.df_table.plot_columns_requested.connect(self.plot_columns_requested.emit)

        # Add panels to splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([380, 620])

        main_layout.addWidget(splitter)
        self._apply_action_button_styles()

    def _apply_action_button_styles(self) -> None:
        """Apply consistent blue/green action styles to Collect and Save buttons."""
        self.btn_collect.setProperty("variant", "primary")
        self.btn_collect.setIcon(Icons.get("collect", color="#FFFFFF"))
        self.btn_collect.setStyleSheet(
            """
            QPushButton {
                background-color: #1565C0;
                color: #FFFFFF;
                border: 1px solid #1976D2;
                border-radius: 6px;
                padding: 2px 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1976D2;
                border-color: #64B5F6;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
                border-color: #1565C0;
            }
            QPushButton:disabled {
                background-color: rgba(21, 101, 192, 90);
                color: rgba(255, 255, 255, 140);
                border: 1px solid rgba(25, 118, 210, 90);
            }
            """
        )

        self.btn_save.setProperty("variant", "success")
        self.btn_save.setIcon(Icons.save(color="#FFFFFF"))
        self.btn_save.setStyleSheet(
            """
            QPushButton {
                background-color: #2E7D32;
                color: #FFFFFF;
                border: 1px solid #388E3C;
                border-radius: 6px;
                padding: 2px 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #388E3C;
                border-color: #4AD994;
            }
            QPushButton:pressed {
                background-color: #1B5E20;
                border-color: #2E7D32;
            }
            QPushButton:disabled {
                background-color: rgba(46, 125, 50, 90);
                color: rgba(255, 255, 255, 140);
                border: 1px solid rgba(56, 142, 60, 90);
            }
            """
        )

    def _on_collect_clicked(self):
        """Warn before overwriting manual edits when re-collecting fit results."""
        if self.df_table.has_modifications():
            reply = QMessageBox.question(
                self,
                tr("Overwrite Manual Edits"),
                tr("Re-collecting fit results will overwrite manual edits in the table. Continue?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
        self.collect_results_requested.emit()

    def _on_table_edited(self, *_args):
        """Propagate direct table edits to the ViewModel and refresh autocomplete."""
        if self.df_table.model is not None:
            df = self.df_table.model._df
            self.completer.setModel(QStringListModel(list(df.columns)))
            self.fit_results_modified.emit(df)

    def _on_table_schema_changed(self, info: dict):
        cols = info.get("columns", [])
        self.completer.setModel(QStringListModel(list(cols)))
        if self.df_table.model is not None:
            self.fit_results_modified.emit(self.df_table.model._df)

    def _on_add_column(self):
        """Emit signal with column name and selected part index."""
        col_name = self.ent_col_name.text().strip()
        part_index = self.cbb_split_fname.currentIndex()

        if col_name and part_index >= 0:
            self.add_column_requested.emit(col_name, part_index)

    def _on_compute_column(self):
        """Emit signal with column name and expression."""
        col_name = self.ent_compute_col_name.text().strip()
        expression = self.ent_compute_expression.text().strip()

        if col_name and expression:
            self.compute_column_requested.emit(col_name, expression)

    def _on_send_to_viz(self):
        """Emit signal with dataframe name."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        df_name = self.ent_send_df_to_viz.text().strip()
        force_replace = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        if df_name:
            self.send_to_viz_requested.emit(df_name, force_replace)

    def populate_split_combobox(self, parts: list):
        """Populate the split filename combobox with parts."""
        self.cbb_split_fname.clear()
        self.cbb_split_fname.addItems(parts)

    def show_results(self, df, *, preserve_view_state: bool = False):
        """Display results dataframe in table using schema-protected editing policy."""
        prev_unlocked = (
            self.df_table.model.policy.unlock_protected
            if (preserve_view_state and self.df_table.model is not None)
            else False
        )
        cols = df.columns if df is not None else ()
        policy = TableEditPolicy.fit_results(
            df_columns=cols, unlock_protected=prev_unlocked
        )
        self.df_table.set_dataframe(
            df,
            fill_colors=True,
            policy=policy,
            preserve_view_state=preserve_view_state,
        )

        # Update autocomplete with column names
        if df is not None and not df.empty:
            column_names = list(df.columns)
            model = QStringListModel(column_names)
            self.completer.setModel(model)

    def clear_results(self):
        """Clear the results table and reset associated controls."""
        self.df_table.clear()
        self.completer.setModel(QStringListModel([]))
        self.cbb_split_fname.clear()
        self.ent_col_name.clear()
        self.ent_compute_col_name.clear()
        self.ent_compute_expression.clear()

    def apply_theme(self, theme: str):
        """Update button icons on theme change."""
        tok = current_tokens()
        c = tok.text_primary
        self._apply_action_button_styles()
        self.btn_split.setIcon(Icons.cut(color=c))
        self.btn_add.setIcon(Icons.plus(color=c))
        self.btn_compute.setIcon(Icons.calc(color=c))
        self.btn_send.setIcon(Icons.send(color=c))
        if hasattr(self, "df_table"):
            self.df_table.apply_theme(theme)
