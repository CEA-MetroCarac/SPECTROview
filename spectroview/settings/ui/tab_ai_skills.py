# spectroview/settings/ui/tab_ai_skills.py
"""AI Skills settings tab: manage built-in and user-defined personalized skills."""

from __future__ import annotations

import os
from typing import List, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from spectroview.ai_features.skills.m_skill_registry import SkillDiagnostic, SkillSpec
from spectroview.i18n import (
    bind_combo_items,
    bind_header_labels,
    bind_placeholder,
    bind_text,
    bind_title,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    tr,
)
from spectroview.settings.ui.skill_editor_dialog import SkillEditorDialog
from spectroview.view.theme import Icons, current_tokens


def _highlight_group_style() -> str:
    return (
        "QGroupBox { border: 1.5px solid #3B82F6; border-radius: 6px; margin-top: 10px; font-weight: bold; } "
        "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 4px; color: #3B82F6; }"
    )


class AISkillsTabPage(QWidget):
    """Settings tab for viewing, creating, importing, editing, and toggling AI skills."""

    configure_working_folder_requested = Signal()

    KEYWORDS = [
        "skill", "skills", "ai skills", "custom skill", "user skill",
        "protocol", "database", "reference", "fitting protocol", "import", "zip",
        "compétence", "compétences", "protocole", "base de données",
        "fähigkeit", "fähigkeiten", "vorlage", "datenbank",
        "навык", "навыки", "протокол", "база данных",
        "技能", "自定义技能", "参考数据库", "拟合协议", "导入",
    ]

    def __init__(self, vm, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.vm = vm
        self._working_folder = ""
        self._all_specs: List[SkillSpec] = []
        self._visible_specs: List[SkillSpec] = []
        self._diagnostics: List[SkillDiagnostic] = []
        self._populating = False
        self._init_ui()
        on_language_changed(self, self._retranslate_dynamic, slot_key="ai_skills_dynamic")

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # ── User Skills Directory Bar ───────────────────────────────────
        self.grp_folder = QGroupBox()
        bind_title(self.grp_folder, "User Skills Directory")
        folder_layout = QHBoxLayout(self.grp_folder)
        folder_layout.setContentsMargins(8, 6, 8, 6)
        folder_layout.setSpacing(6)

        self.lbl_folder_path = QLabel("")
        self.lbl_folder_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_folder_path.setStyleSheet("font-size: 11px;")
        folder_layout.addWidget(self.lbl_folder_path, 1)

        self.btn_configure_folder = QPushButton()
        bind_text(self.btn_configure_folder, "Configure Working Folder…")
        self.btn_configure_folder.clicked.connect(self.configure_working_folder_requested.emit)
        folder_layout.addWidget(self.btn_configure_folder)

        self.btn_open_folder = QPushButton()
        bind_text(self.btn_open_folder, "Open Folder")
        self.btn_open_folder.setIcon(Icons.open())
        bind_tooltip(self.btn_open_folder, "Open the user skills folder in the system file manager")
        self.btn_open_folder.clicked.connect(self._on_open_folder)
        folder_layout.addWidget(self.btn_open_folder)

        self.btn_reload = QPushButton()
        bind_text(self.btn_reload, "Reload")
        self.btn_reload.setIcon(Icons.refresh())
        bind_tooltip(self.btn_reload, "Reload built-in and user skills from disk")
        self.btn_reload.clicked.connect(self.refresh_skills)
        folder_layout.addWidget(self.btn_reload)

        layout.addWidget(self.grp_folder)

        # ── Action Toolbar ──────────────────────────────────────────────
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.btn_new = QPushButton()
        bind_text(self.btn_new, "New Skill")
        self.btn_new.setIcon(Icons.plus())
        bind_tooltip(self.btn_new, "Create a new personalized AI skill from a template")
        self.btn_new.clicked.connect(self._on_new_skill)

        self.btn_import_folder = QPushButton()
        bind_text(self.btn_import_folder, "Import Folder…")
        self.btn_import_folder.setIcon(Icons.folder())
        bind_tooltip(self.btn_import_folder, "Import a skill package from a local folder containing SKILL.md")
        self.btn_import_folder.clicked.connect(self._on_import_folder)

        self.btn_import_zip = QPushButton()
        bind_text(self.btn_import_zip, "Import ZIP…")
        self.btn_import_zip.setIcon(Icons.open())
        bind_tooltip(self.btn_import_zip, "Safely import a skill package from a ZIP archive")
        self.btn_import_zip.clicked.connect(self._on_import_zip)

        self.btn_edit = QPushButton()
        bind_text(self.btn_edit, "Edit")
        self.btn_edit.setIcon(Icons.edit())
        self.btn_edit.clicked.connect(self._on_edit_skill)

        self.btn_duplicate = QPushButton()
        bind_text(self.btn_duplicate, "Customize Copy")
        self.btn_duplicate.setIcon(Icons.duplicate())
        bind_tooltip(self.btn_duplicate, "Create an editable user copy of the selected skill")
        self.btn_duplicate.clicked.connect(self._on_duplicate_skill)

        self.btn_delete = QPushButton()
        bind_text(self.btn_delete, "Delete")
        self.btn_delete.setIcon(Icons.trash())
        self.btn_delete.clicked.connect(self._on_delete_skill)

        for btn in (
            self.btn_new,
            self.btn_import_folder,
            self.btn_import_zip,
            self.btn_edit,
            self.btn_duplicate,
            self.btn_delete,
        ):
            toolbar.addWidget(btn)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        # ── Filter Row ──────────────────────────────────────────────────
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)

        self.edit_filter = QLineEdit()
        bind_placeholder(self.edit_filter, "Filter skills by name, category, or description…")
        self.edit_filter.setClearButtonEnabled(True)
        self.edit_filter.textChanged.connect(self._apply_table_filter)
        filter_row.addWidget(self.edit_filter, 1)

        self.cbb_source_filter = QComboBox()
        bind_combo_items(
            self.cbb_source_filter,
            [
                ("All", "all"),
                ("Built-in", "builtin"),
                ("User", "user"),
            ],
        )
        self.cbb_source_filter.currentIndexChanged.connect(self._apply_table_filter)
        filter_row.addWidget(self.cbb_source_filter)
        layout.addLayout(filter_row)

        # ── Diagnostics Banner (hidden when clean) ──────────────────────
        self.lbl_diagnostics = QLabel("")
        self.lbl_diagnostics.setWordWrap(True)
        self.lbl_diagnostics.setVisible(False)
        self.lbl_diagnostics.setStyleSheet(
            "color: #FFA726; font-size: 11px; padding: 3px 6px; "
            "border: 1px solid rgba(255, 167, 38, 0.45); border-radius: 4px;"
        )
        layout.addWidget(self.lbl_diagnostics)

        # ── Split Table + Inspector ─────────────────────────────────────
        splitter = QSplitter(Qt.Vertical)

        self.tbl_skills = QTableWidget(0, 5)
        self.tbl_skills.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_skills.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_skills.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_skills.verticalHeader().setVisible(False)
        self.tbl_skills.setAlternatingRowColors(True)
        bind_header_labels(
            self.tbl_skills,
            ["Active", "Name", "Source", "Category", "Description"],
        )
        hdr = self.tbl_skills.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_skills.itemChanged.connect(self._on_table_item_changed)
        self.tbl_skills.itemSelectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self.tbl_skills)

        # Inspector Panel
        self.grp_inspector = QGroupBox()
        bind_title(self.grp_inspector, "Skill Inspector")
        insp_layout = QVBoxLayout(self.grp_inspector)
        insp_layout.setContentsMargins(8, 6, 8, 6)
        insp_layout.setSpacing(4)

        top_insp = QHBoxLayout()
        self.lbl_insp_meta = QLabel("")
        self.lbl_insp_meta.setWordWrap(True)
        self.lbl_insp_meta.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_insp_meta.setStyleSheet(f"color: {current_tokens().text_muted}; font-size: 11px;")
        top_insp.addWidget(self.lbl_insp_meta, 1)

        self.cbb_preview_file = QComboBox()
        self.cbb_preview_file.setMinimumWidth(190)
        self.cbb_preview_file.currentIndexChanged.connect(self._on_preview_file_changed)
        top_insp.addWidget(self.cbb_preview_file)
        insp_layout.addLayout(top_insp)

        self.txt_preview = QPlainTextEdit()
        self.txt_preview.setReadOnly(True)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(max(9, mono.pointSize() - 1))
        self.txt_preview.setFont(mono)
        insp_layout.addWidget(self.txt_preview, 1)

        splitter.addWidget(self.grp_inspector)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self._update_action_states()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_working_folder(self, folder: str) -> None:
        self._working_folder = (folder or "").strip()
        self._update_folder_bar()
        self.refresh_skills()

    def refresh_skills(self) -> None:
        wf = self._working_folder or self.vm.settings.get_working_folder()
        self._working_folder = (wf or "").strip()
        self._update_folder_bar()
        try:
            self._all_specs, self._diagnostics = self.vm.list_skills(working_folder=self._working_folder)
        except Exception as exc:  # noqa: BLE001
            self._all_specs = []
            self._diagnostics = []
            self.lbl_diagnostics.setText(str(exc))
            self.lbl_diagnostics.setVisible(True)
        else:
            self._update_diagnostics_banner()
        self._apply_table_filter()

    def highlight_search(self, query: str) -> None:
        q = (query or "").strip().lower()
        if q and any(term in q or q in term for term in ("skill", "protocol", "database", "zip", "import")):
            self.grp_folder.setStyleSheet(_highlight_group_style())
        else:
            self.grp_folder.setStyleSheet("")

    def refresh_theme_styles(self) -> None:
        muted = current_tokens().text_muted
        self.lbl_insp_meta.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self._update_folder_bar()

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _update_folder_bar(self) -> None:
        skills_dir = self.vm.get_skills_folder(self._working_folder)
        has_folder = bool(skills_dir)
        self.btn_configure_folder.setVisible(not has_folder)
        self.btn_open_folder.setEnabled(has_folder)
        self.btn_new.setEnabled(has_folder)
        self.btn_import_folder.setEnabled(has_folder)
        self.btn_import_zip.setEnabled(has_folder)
        if has_folder:
            self.lbl_folder_path.setText(skills_dir)
            self.lbl_folder_path.setStyleSheet(
                f"color: {current_tokens().text_secondary}; font-size: 11px;"
            )
        else:
            self.lbl_folder_path.setText(
                tr("No Working Folder configured. Set one in General to add user skills.")
            )
            self.lbl_folder_path.setStyleSheet("color: #FFA726; font-size: 11px;")

    def _update_diagnostics_banner(self) -> None:
        if not self._diagnostics:
            self.lbl_diagnostics.setVisible(False)
            self.lbl_diagnostics.setText("")
            return
        lines: List[str] = []
        for diag in self._diagnostics:
            prefix = tr("Invalid") if not diag.valid else tr("Warning")
            msgs = "; ".join(diag.errors or diag.warnings)
            lines.append(f"[{prefix}] {diag.name}: {msgs}")
        self.lbl_diagnostics.setText("\n".join(lines[:4]))
        self.lbl_diagnostics.setVisible(True)

    def _apply_table_filter(self) -> None:
        prev_selected = self._selected_spec()
        prev_key = (prev_selected.source, prev_selected.name) if prev_selected else None

        q = self.edit_filter.text().strip().lower()
        src_filter = combo_data_or_text(self.cbb_source_filter) or "all"

        self._visible_specs = []
        for spec in self._all_specs:
            if src_filter in ("builtin", "user") and spec.source != src_filter:
                continue
            if q:
                haystack = f"{spec.name} {spec.category} {spec.description} {' '.join(spec.triggers)}".lower()
                if q not in haystack:
                    continue
            self._visible_specs.append(spec)

        self._populating = True
        try:
            self.tbl_skills.setRowCount(len(self._visible_specs))
            restore_row = -1
            for row, spec in enumerate(self._visible_specs):
                chk_item = QTableWidgetItem("")
                chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                chk_item.setCheckState(Qt.Checked if spec.enabled else Qt.Unchecked)
                chk_item.setData(Qt.UserRole, spec.name)

                name_item = QTableWidgetItem(spec.name)
                if spec.overrides_builtin:
                    name_item.setToolTip(tr("Overrides the built-in skill with the same name."))

                src_label = tr("Built-in") if spec.source == "builtin" else tr("User")
                src_item = QTableWidgetItem(src_label)
                src_item.setData(Qt.UserRole, spec.source)

                cat_item = QTableWidgetItem(spec.category)
                desc_item = QTableWidgetItem(" ".join(spec.description.split()))

                self.tbl_skills.setItem(row, 0, chk_item)
                self.tbl_skills.setItem(row, 1, name_item)
                self.tbl_skills.setItem(row, 2, src_item)
                self.tbl_skills.setItem(row, 3, cat_item)
                self.tbl_skills.setItem(row, 4, desc_item)

                if prev_key is not None and (spec.source, spec.name) == prev_key:
                    restore_row = row
        finally:
            self._populating = False

        if restore_row >= 0:
            self.tbl_skills.selectRow(restore_row)
        elif self._visible_specs:
            self.tbl_skills.selectRow(0)
        else:
            self._clear_inspector()
        self._update_action_states()

    def _selected_spec(self) -> Optional[SkillSpec]:
        rows = self.tbl_skills.selectionModel().selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        if 0 <= row < len(self._visible_specs):
            return self._visible_specs[row]
        return None

    def _update_action_states(self) -> None:
        spec = self._selected_spec()
        has_folder = bool(self.vm.get_skills_folder(self._working_folder))
        if spec is None:
            self.btn_edit.setEnabled(False)
            self.btn_duplicate.setEnabled(False)
            self.btn_delete.setEnabled(False)
            return

        is_user = spec.source == "user"
        self.btn_edit.setEnabled(is_user and has_folder)
        self.btn_delete.setEnabled(is_user and has_folder)
        self.btn_duplicate.setEnabled(has_folder)
        if not is_user:
            bind_tooltip(self.btn_edit, "Built-in skills are read-only. Click 'Customize Copy' to create an editable copy.")
            bind_tooltip(self.btn_delete, "Built-in skills cannot be deleted.")
        else:
            bind_tooltip(self.btn_edit, "Edit the selected user skill")
            bind_tooltip(self.btn_delete, "Delete the selected user skill")

    def _clear_inspector(self) -> None:
        self.lbl_insp_meta.setText(tr("Select a skill to inspect its metadata and instructions."))
        self.cbb_preview_file.blockSignals(True)
        self.cbb_preview_file.clear()
        self.cbb_preview_file.blockSignals(False)
        self.txt_preview.setPlainText("")

    def _populate_inspector(self, spec: SkillSpec) -> None:
        src_label = tr("Built-in") if spec.source == "builtin" else tr("User")
        ws_text = ", ".join(spec.workspaces) if spec.workspaces else "-"
        trig_text = ", ".join(spec.triggers[:10]) if spec.triggers else "-"
        self.lbl_insp_meta.setText(
            f"<b>{spec.name}</b> · {src_label} · {spec.category} · "
            f"{tr('Workspaces')}: {ws_text} · {tr('Triggers')}: {trig_text}"
        )
        self.cbb_preview_file.blockSignals(True)
        self.cbb_preview_file.clear()
        self.cbb_preview_file.addItem("SKILL.md", "SKILL.md")
        for ref in spec.references:
            self.cbb_preview_file.addItem(f"references/{ref}", f"references/{ref}")
        for dat in spec.data_files:
            self.cbb_preview_file.addItem(f"data/{dat}", f"data/{dat}")
        self.cbb_preview_file.blockSignals(False)
        self._on_preview_file_changed(0)

    def _on_preview_file_changed(self, _index: int) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        rel = self.cbb_preview_file.currentData() or "SKILL.md"
        try:
            content = self.vm.read_skill_file(spec.skill_dir, str(rel))
            if len(content) > 40000:
                content = content[:40000] + "\n\n..."
            self.txt_preview.setPlainText(content)
        except Exception as exc:  # noqa: BLE001
            self.txt_preview.setPlainText(str(exc))

    def _retranslate_dynamic(self) -> None:
        self._update_folder_bar()
        self._update_diagnostics_banner()
        self._apply_table_filter()

    # ------------------------------------------------------------------
    # Slots & Actions
    # ------------------------------------------------------------------

    def _on_selection_changed(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            self._clear_inspector()
        else:
            self._populate_inspector(spec)
        self._update_action_states()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating or item.column() != 0:
            return
        skill_name = str(item.data(Qt.UserRole) or "")
        if not skill_name:
            return
        enabled = item.checkState() == Qt.Checked
        self.vm.set_skill_enabled(skill_name, enabled)
        self.refresh_skills()

    def _on_open_folder(self) -> None:
        skills_dir = self.vm.get_skills_folder(self._working_folder)
        if not skills_dir:
            return
        os.makedirs(skills_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(skills_dir))

    def _on_new_skill(self) -> None:
        if not self.vm.get_skills_folder(self._working_folder):
            return
        dlg = SkillEditorDialog(
            self.vm,
            existing_spec=None,
            working_folder=self._working_folder,
            parent=self,
        )
        if dlg.exec():
            self.refresh_skills()

    def _on_edit_skill(self) -> None:
        spec = self._selected_spec()
        if spec is None or spec.source != "user":
            return
        dlg = SkillEditorDialog(
            self.vm,
            existing_spec=spec,
            working_folder=self._working_folder,
            parent=self,
        )
        if dlg.exec():
            self.refresh_skills()

    def _on_duplicate_skill(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        default_name = f"{spec.name}-custom"
        new_name, ok = QInputDialog.getText(
            self,
            tr("Customize Copy"),
            tr("New user skill name:"),
            text=default_name,
        )
        if not ok or not new_name.strip():
            return
        try:
            self.vm.duplicate_skill_to_user(
                spec.name,
                new_name=new_name.strip(),
                overwrite=False,
                working_folder=self._working_folder,
            )
        except FileExistsError:
            ans = QMessageBox.question(
                self,
                tr("Overwrite Skill"),
                tr("A user skill named '{name}' already exists. Overwrite it?", name=new_name.strip()),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            self.vm.duplicate_skill_to_user(
                spec.name,
                new_name=new_name.strip(),
                overwrite=True,
                working_folder=self._working_folder,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Duplicate Skill Failed"), str(exc))
            return
        self.refresh_skills()

    def _on_import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Import AI Skill Folder"), "")
        if not folder:
            return
        try:
            installed, warnings = self.vm.import_skill_from_folder(
                folder,
                overwrite=False,
                working_folder=self._working_folder,
            )
        except FileExistsError:
            ans = QMessageBox.question(
                self,
                tr("Overwrite Skill"),
                tr("A skill with the same name already exists. Overwrite it?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            try:
                installed, warnings = self.vm.import_skill_from_folder(
                    folder,
                    overwrite=True,
                    working_folder=self._working_folder,
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, tr("Import Skill Failed"), str(exc))
                return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Import Skill Failed"), str(exc))
            return

        msg = tr("Imported skill '{name}'.", name=installed.name)
        if warnings:
            msg += "\n\n" + "\n".join(warnings)
        QMessageBox.information(self, tr("Skill Imported"), msg)
        self.refresh_skills()

    def _on_import_zip(self) -> None:
        zpath, _ = QFileDialog.getOpenFileName(
            self,
            tr("Import AI Skill ZIP Archive"),
            "",
            tr("ZIP Archives (*.zip)"),
        )
        if not zpath:
            return
        try:
            installed, warnings = self.vm.import_skill_from_zip(
                zpath,
                overwrite=False,
                working_folder=self._working_folder,
            )
        except FileExistsError:
            ans = QMessageBox.question(
                self,
                tr("Overwrite Skill"),
                tr("A skill with the same name already exists. Overwrite it?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            try:
                installed, warnings = self.vm.import_skill_from_zip(
                    zpath,
                    overwrite=True,
                    working_folder=self._working_folder,
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, tr("Import Skill Failed"), str(exc))
                return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Import Skill Failed"), str(exc))
            return

        msg = tr("Imported skill '{name}'.", name=installed.name)
        if warnings:
            msg += "\n\n" + "\n".join(warnings)
        QMessageBox.information(self, tr("Skill Imported"), msg)
        self.refresh_skills()

    def _on_delete_skill(self) -> None:
        spec = self._selected_spec()
        if spec is None or spec.source != "user":
            return
        ans = QMessageBox.question(
            self,
            tr("Delete AI Skill"),
            tr("Delete user skill '{name}' and its supporting files?", name=spec.name),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        try:
            self.vm.delete_user_skill(spec.name, working_folder=self._working_folder)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Delete Skill Failed"), str(exc))
            return
        self.refresh_skills()
