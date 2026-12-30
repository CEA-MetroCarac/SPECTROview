# spectroview/settings/ui/skill_editor_dialog.py
"""Modal dialog for creating or editing a user-defined SPECTROview AI skill."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spectroview.ai_features.skills.m_skill_manager import (
    SKILL_TEMPLATES,
    format_skill_markdown,
    normalize_skill_name,
    validate_skill_markdown,
)
from spectroview.ai_features.skills.m_skill_registry import SkillSpec, _parse_frontmatter
from spectroview.i18n import (
    bind_combo_items,
    bind_placeholder,
    bind_tab_text,
    bind_text,
    bind_window_title,
    combo_data_or_text,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.view.theme import Icons, current_tokens


_CATEGORY_ITEMS = [
    ("General", "general"),
    ("Fitting", "fitting"),
    ("Reference Database", "reference-database"),
    ("Interpretation", "interpretation"),
    ("Visualization", "visualization"),
    ("Workflow", "workflow"),
]

_TEMPLATE_ITEMS = [
    ("Blank Skill", "blank"),
    ("Raman / PL Fitting Protocol", "fitting_protocol"),
    ("Scientific Reference Database", "reference_database"),
    ("Analysis & Visualization Workflow", "analysis_workflow"),
]


class SkillEditorDialog(QDialog):
    """Create or edit a personalized user AI skill (``SKILL.md`` + resources)."""

    def __init__(
        self,
        vm,
        *,
        existing_spec: Optional[SkillSpec] = None,
        working_folder: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.vm = vm
        self._existing_spec = existing_spec
        self._working_folder = working_folder
        self._staged_resources: List[Tuple[str, str]] = []  # (subdir, abs_src_path)
        self._saved_dir: Optional[Path] = None
        self._updating_from_form = False

        if existing_spec is None:
            bind_window_title(self, "New AI Skill")
        else:
            self.setWindowTitle(tr("Edit AI Skill — {name}", name=existing_spec.name))

        self.resize(760, 620)
        self.setMinimumSize(620, 480)
        self._init_ui()
        if existing_spec is not None:
            self._load_existing(existing_spec)
        else:
            self._apply_template("blank")
        self._update_validation_status()

    @property
    def saved_skill_dir(self) -> Optional[Path]:
        """Directory path of the created or edited skill after dialog acceptance."""
        return self._saved_dir

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Metadata form
        form = QFormLayout()
        form.setSpacing(6)

        if self._existing_spec is None:
            self.cbb_template = QComboBox()
            bind_combo_items(self.cbb_template, _TEMPLATE_ITEMS)
            self.cbb_template.currentIndexChanged.connect(self._on_template_changed)
            lbl_tpl = QLabel()
            bind_text(lbl_tpl, "Starter template:")
            form.addRow(lbl_tpl, self.cbb_template)
        else:
            self.cbb_template = None

        self.edit_name = QLineEdit()
        bind_placeholder(self.edit_name, "e.g. mos2-raman-protocol")
        if self._existing_spec is not None:
            self.edit_name.setReadOnly(True)
        self.edit_name.textChanged.connect(self._on_metadata_changed)
        lbl_name = QLabel()
        bind_text(lbl_name, "Skill name (ID):")
        form.addRow(lbl_name, self.edit_name)

        self.cbb_category = QComboBox()
        bind_combo_items(self.cbb_category, _CATEGORY_ITEMS)
        self.cbb_category.currentIndexChanged.connect(self._on_metadata_changed)
        lbl_cat = QLabel()
        bind_text(lbl_cat, "Category:")
        form.addRow(lbl_cat, self.cbb_category)

        self.edit_description = QLineEdit()
        bind_placeholder(
            self.edit_description,
            "Short summary describing when the AI Agent should use this skill",
        )
        self.edit_description.textChanged.connect(self._on_metadata_changed)
        lbl_desc = QLabel()
        bind_text(lbl_desc, "Description:")
        form.addRow(lbl_desc, self.edit_description)

        ws_row = QHBoxLayout()
        self.chk_ws_spectra = QCheckBox()
        bind_text(self.chk_ws_spectra, "Spectra")
        self.chk_ws_maps = QCheckBox()
        bind_text(self.chk_ws_maps, "Maps")
        self.chk_ws_graphs = QCheckBox()
        bind_text(self.chk_ws_graphs, "Graphs")
        for chk in (self.chk_ws_spectra, self.chk_ws_maps, self.chk_ws_graphs):
            chk.stateChanged.connect(self._on_metadata_changed)
            ws_row.addWidget(chk)
        ws_row.addStretch(1)
        lbl_ws = QLabel()
        bind_text(lbl_ws, "Workspaces:")
        form.addRow(lbl_ws, ws_row)

        self.edit_triggers = QLineEdit()
        bind_placeholder(
            self.edit_triggers,
            "Comma-separated keywords, e.g. mos2 protocol, optimized fit, graphene db",
        )
        self.edit_triggers.textChanged.connect(self._on_metadata_changed)
        lbl_trig = QLabel()
        bind_text(lbl_trig, "Triggers:")
        form.addRow(lbl_trig, self.edit_triggers)

        layout.addLayout(form)

        # Tabs: Instructions + Supporting Resources
        self.tabs = QTabWidget()

        inst_tab = QWidget()
        inst_layout = QVBoxLayout(inst_tab)
        inst_layout.setContentsMargins(6, 6, 6, 6)
        self.edit_markdown = QPlainTextEdit()
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(max(9, mono.pointSize()))
        self.edit_markdown.setFont(mono)
        self.edit_markdown.textChanged.connect(self._update_validation_status)
        inst_layout.addWidget(self.edit_markdown, 1)

        res_tab = QWidget()
        res_layout = QVBoxLayout(res_tab)
        res_layout.setContentsMargins(6, 6, 6, 6)
        lbl_res_hint = QLabel()
        bind_text(
            lbl_res_hint,
            "Attach Markdown/text guides to references/ or CSV/TSV/JSON/YAML scientific databases to data/. Executable scripts are blocked.",
        )
        lbl_res_hint.setStyleSheet(f"color: {current_tokens().text_muted}; font-size: 11px;")
        lbl_res_hint.setWordWrap(True)
        res_layout.addWidget(lbl_res_hint)

        res_btns = QHBoxLayout()
        self.btn_add_ref = QPushButton()
        bind_text(self.btn_add_ref, "Add Reference…")
        self.btn_add_ref.setIcon(Icons.plus())
        self.btn_add_ref.clicked.connect(lambda: self._on_add_resource("references"))

        self.btn_add_data = QPushButton()
        bind_text(self.btn_add_data, "Add Data File…")
        self.btn_add_data.setIcon(Icons.plus())
        self.btn_add_data.clicked.connect(lambda: self._on_add_resource("data"))

        self.btn_remove_res = QPushButton()
        bind_text(self.btn_remove_res, "Remove")
        self.btn_remove_res.setIcon(Icons.trash())
        self.btn_remove_res.clicked.connect(self._on_remove_resource)

        res_btns.addWidget(self.btn_add_ref)
        res_btns.addWidget(self.btn_add_data)
        res_btns.addWidget(self.btn_remove_res)
        res_btns.addStretch(1)
        res_layout.addLayout(res_btns)

        self.lst_resources = QListWidget()
        res_layout.addWidget(self.lst_resources, 1)

        self.tabs.addTab(inst_tab, "")
        self.tabs.addTab(res_tab, "")
        bind_tab_text(self.tabs, 0, "Instructions (SKILL.md)")
        bind_tab_text(self.tabs, 1, "Supporting Resources")
        layout.addWidget(self.tabs, 1)

        # Validation status bar
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.lbl_status)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        self._save_btn = buttons.button(QDialogButtonBox.Save)
        layout.addWidget(buttons)

    def _apply_template(self, tpl_key: str) -> None:
        tpl = SKILL_TEMPLATES.get(tpl_key, SKILL_TEMPLATES["blank"])
        self._updating_from_form = True
        try:
            set_combo_by_data_or_text(self.cbb_category, tpl["category"])
            self.chk_ws_spectra.setChecked("spectra" in tpl["workspaces"])
            self.chk_ws_maps.setChecked("maps" in tpl["workspaces"])
            self.chk_ws_graphs.setChecked("graphs" in tpl["workspaces"])
            self.edit_triggers.setText(", ".join(tpl["triggers"]))
            slug = normalize_skill_name(self.edit_name.text()) or "my-custom-skill"
            desc = self.edit_description.text().strip() or tr(
                "Describe when the AI Agent should use this skill."
            )
            self.edit_markdown.setPlainText(
                format_skill_markdown(
                    slug,
                    desc,
                    category=tpl["category"],
                    workspaces=tpl["workspaces"],
                    triggers=tpl["triggers"],
                    body=tpl["body"],
                )
            )
        finally:
            self._updating_from_form = False
        self._update_validation_status()

    def _on_template_changed(self, _idx: int) -> None:
        if self.cbb_template is None:
            return
        key = combo_data_or_text(self.cbb_template) or "blank"
        self._apply_template(key)

    def _load_existing(self, spec: SkillSpec) -> None:
        self._updating_from_form = True
        try:
            raw = self.vm.read_skill_file(spec.skill_dir, "SKILL.md")
            self.edit_name.setText(spec.name)
            set_combo_by_data_or_text(self.cbb_category, spec.category or "general")
            self.edit_description.setText(spec.description)
            self.chk_ws_spectra.setChecked("spectra" in spec.workspaces)
            self.chk_ws_maps.setChecked("maps" in spec.workspaces)
            self.chk_ws_graphs.setChecked("graphs" in spec.workspaces)
            self.edit_triggers.setText(", ".join(spec.triggers))
            self.edit_markdown.setPlainText(raw)
        finally:
            self._updating_from_form = False
        self._refresh_resource_list()

    def _on_metadata_changed(self) -> None:
        if self._updating_from_form:
            return
        raw = self.edit_markdown.toPlainText()
        _meta, body, _err = _parse_frontmatter(raw)
        slug = (
            self._existing_spec.name
            if self._existing_spec is not None
            else (normalize_skill_name(self.edit_name.text()) or "my-custom-skill")
        )
        desc = self.edit_description.text().strip()
        if not desc:
            self._update_validation_status()
            return
        ws = self._selected_workspaces()
        triggers = [t.strip() for t in self.edit_triggers.text().split(",") if t.strip()]
        cat = combo_data_or_text(self.cbb_category) or "general"
        try:
            updated = format_skill_markdown(
                slug,
                desc,
                category=cat,
                workspaces=ws,
                triggers=triggers,
                body=body,
            )
            self._updating_from_form = True
            self.edit_markdown.setPlainText(updated)
        except ValueError:
            pass
        finally:
            self._updating_from_form = False
        self._update_validation_status()

    def _selected_workspaces(self) -> List[str]:
        out: List[str] = []
        if self.chk_ws_spectra.isChecked():
            out.append("spectra")
        if self.chk_ws_maps.isChecked():
            out.append("maps")
        if self.chk_ws_graphs.isChecked():
            out.append("graphs")
        return out

    def _refresh_resource_list(self) -> None:
        self.lst_resources.clear()
        if self._existing_spec is not None:
            for fname in self._existing_spec.references:
                item = QListWidgetItem(f"references/{fname}")
                item.setData(Qt.UserRole, ("existing", f"references/{fname}"))
                self.lst_resources.addItem(item)
            for fname in self._existing_spec.data_files:
                item = QListWidgetItem(f"data/{fname}")
                item.setData(Qt.UserRole, ("existing", f"data/{fname}"))
                self.lst_resources.addItem(item)
        for subdir, src_path in self._staged_resources:
            item = QListWidgetItem(f"{subdir}/{Path(src_path).name}")
            item.setData(Qt.UserRole, ("staged", (subdir, src_path)))
            self.lst_resources.addItem(item)

    def _on_add_resource(self, subdir: str) -> None:
        if subdir == "references":
            filt = tr("Reference Files (*.md *.txt)")
            title = tr("Select Reference File")
        else:
            filt = tr("Data Files (*.csv *.tsv *.json *.yaml *.yml *.txt *.md)")
            title = tr("Select Scientific Data File")
        path, _ = QFileDialog.getOpenFileName(self, title, "", filt)
        if not path:
            return
        if self._existing_spec is None:
            self._staged_resources.append((subdir, path))
            self._refresh_resource_list()
            return
        try:
            self.vm.add_skill_resource(
                self._existing_spec.skill_dir,
                path,
                subdir=subdir,
                overwrite=False,
                working_folder=self._working_folder,
            )
        except FileExistsError:
            ans = QMessageBox.question(
                self,
                tr("Overwrite Resource"),
                tr("'{name}' already exists in this skill. Overwrite it?", name=Path(path).name),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            try:
                self.vm.add_skill_resource(
                    self._existing_spec.skill_dir,
                    path,
                    subdir=subdir,
                    overwrite=True,
                    working_folder=self._working_folder,
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, tr("Add Resource Failed"), str(exc))
                return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Add Resource Failed"), str(exc))
            return

        # Refresh local spec snapshot
        specs, _ = self.vm.list_skills(working_folder=self._working_folder)
        for s in specs:
            if s.skill_dir == self._existing_spec.skill_dir:
                self._existing_spec = s
                break
        self._refresh_resource_list()

    def _on_remove_resource(self) -> None:
        item = self.lst_resources.currentItem()
        if item is None:
            return
        kind, payload = item.data(Qt.UserRole)
        if kind == "staged":
            self._staged_resources = [r for r in self._staged_resources if r != payload]
            self._refresh_resource_list()
            return
        if self._existing_spec is None:
            return
        rel_path = str(payload)
        ans = QMessageBox.question(
            self,
            tr("Remove Resource"),
            tr("Remove '{path}' from this skill?", path=rel_path),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        self.vm.remove_skill_resource(
            self._existing_spec.skill_dir,
            rel_path,
            working_folder=self._working_folder,
        )
        specs, _ = self.vm.list_skills(working_folder=self._working_folder)
        for s in specs:
            if s.skill_dir == self._existing_spec.skill_dir:
                self._existing_spec = s
                break
        self._refresh_resource_list()

    def _update_validation_status(self) -> None:
        raw = self.edit_markdown.toPlainText()
        fallback = self._existing_spec.name if self._existing_spec is not None else self.edit_name.text()
        valid, errors, warnings, _meta = validate_skill_markdown(raw, fallback_name=fallback)
        if not valid:
            self.lbl_status.setText("✕ " + " | ".join(errors))
            self.lbl_status.setStyleSheet("color: #D14343; font-size: 11px;")
            if self._save_btn is not None:
                self._save_btn.setEnabled(False)
        elif warnings:
            self.lbl_status.setText("⚠ " + " | ".join(warnings))
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
            if self._save_btn is not None:
                self._save_btn.setEnabled(True)
        else:
            self.lbl_status.setText(tr("✓ Valid SKILL.md format"))
            self.lbl_status.setStyleSheet("color: #1E9E5A; font-size: 11px;")
            if self._save_btn is not None:
                self._save_btn.setEnabled(True)

    def _on_save(self) -> None:
        raw = self.edit_markdown.toPlainText()
        fallback = (
            self._existing_spec.name
            if self._existing_spec is not None
            else normalize_skill_name(self.edit_name.text())
        )
        valid, errors, _warnings, meta = validate_skill_markdown(raw, fallback_name=fallback)
        if not valid:
            QMessageBox.warning(self, tr("Invalid Skill"), "\n".join(errors))
            return

        if self._existing_spec is not None:
            try:
                self.vm.save_user_skill(
                    self._existing_spec.skill_dir,
                    raw,
                    working_folder=self._working_folder,
                )
                self._saved_dir = self._existing_spec.skill_dir
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, tr("Save Skill Failed"), str(exc))
                return
            self.accept()
            return

        slug = normalize_skill_name(self.edit_name.text() or str(meta.get("name", "")))
        desc = self.edit_description.text().strip() or str(meta.get("description", "")).strip()
        try:
            created = self.vm.create_user_skill(
                slug,
                desc,
                category=combo_data_or_text(self.cbb_category) or "general",
                workspaces=self._selected_workspaces(),
                triggers=[t.strip() for t in self.edit_triggers.text().split(",") if t.strip()],
                body=_parse_frontmatter(raw)[1],
                overwrite=False,
                working_folder=self._working_folder,
            )
        except FileExistsError:
            QMessageBox.warning(
                self,
                tr("Skill Already Exists"),
                tr("A user skill named '{name}' already exists. Choose another name.", name=slug),
            )
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Create Skill Failed"), str(exc))
            return

        # Persist exact markdown text + any staged resource files
        self.vm.save_user_skill(created, raw, working_folder=self._working_folder)
        for subdir, src_path in self._staged_resources:
            try:
                self.vm.add_skill_resource(
                    created,
                    src_path,
                    subdir=subdir,
                    overwrite=True,
                    working_folder=self._working_folder,
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(
                    self,
                    tr("Add Resource Failed"),
                    tr("Could not attach '{name}': {error}", name=Path(src_path).name, error=exc),
                )
        self._saved_dir = created
        self.accept()
