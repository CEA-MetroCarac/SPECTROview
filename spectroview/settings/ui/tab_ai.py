# spectroview/settings/ui/tab_ai.py
"""AI settings tab: LLM provider credentials, connection tests, and MCP server options."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_combo_items,
    bind_placeholder,
    bind_text,
    bind_title,
    bind_tooltip,
    on_language_changed,
    tr,
)
from spectroview.settings.m_settings import MSettings
from spectroview.view.theme import current_tokens


def _highlight_group_style() -> str:
    return (
        "QGroupBox { border: 1.5px solid #3B82F6; border-radius: 6px; margin-top: 10px; font-weight: bold; } "
        "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 4px; color: #3B82F6; }"
    )


def _highlight_label_style() -> str:
    return "background-color: rgba(59, 130, 246, 0.2); border: 1px solid #3B82F6; border-radius: 4px; padding: 2px 4px; color: #3B82F6; font-weight: bold;"


class AISettingsTabPage(QWidget):
    """The AI Settings tab: provider credentials, model selection, and local MCP server."""

    KEYWORDS = [
        "ai", "ia", "chat", "llm", "agent", "assistant", "openai", "anthropic",
        "gemini", "deepseek", "mistral", "ollama", "custom", "personnalisé", "api", "key", "clé",
        "url", "base url", "model", "models", "modèle", "test", "test connection", "connexion",
        "mcp", "server", "serveur", "port", "endpoint", "protocol", "protocole", "turns", "loop", "max turns", "tours", "boucle", "schritte", "шаги", "轮次",
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._searchable_rows: list[tuple[list[str], QLabel, bool]] = []
        self._init_ui()

    def _init_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ───── API Keys ─────
        self.grp_api = QGroupBox()
        bind_title(self.grp_api, "LLM Provider Configuration")
        api_layout = QVBoxLayout(self.grp_api)
        api_layout.setContentsMargins(8, 8, 8, 8)
        api_layout.setSpacing(6)

        self._lbl_vault_note = QLabel()
        bind_text(
            self._lbl_vault_note,
            "🔒 API keys are securely stored in the system credential vault and excluded from config backups.",
        )
        self._lbl_vault_note.setStyleSheet(
            f"color: {current_tokens().text_muted}; font-size: 11px; font-style: italic; margin-bottom: 4px;"
        )
        api_layout.addWidget(self._lbl_vault_note)

        def add_api_row(
            box_layout: QVBoxLayout,
            label: str,
            widget: QWidget,
            tooltip: str = "",
            is_preset: bool = False,
            keywords: list[str] | None = None,
        ) -> QLabel:
            row = QHBoxLayout()
            lbl = QLabel()
            bind_text(lbl, label)
            lbl.setFixedWidth(130)
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            if tooltip:
                bind_tooltip(lbl, tooltip)
                bind_tooltip(widget, tooltip)
            row.addWidget(lbl)
            row.addWidget(widget, 1)
            box_layout.addLayout(row)
            terms = [label.lower(), tr(label).lower(), tooltip.lower(), tr(tooltip).lower()]
            if keywords:
                terms.extend(keywords)
            self._searchable_rows.append((terms, lbl, is_preset))
            return lbl

        self.edit_custom = QLineEdit()
        self.edit_custom.setEchoMode(QLineEdit.Password)
        bind_placeholder(
            self.edit_custom,
            "Enter custom API key or leave blank if self-hosted / not needed",
        )
        add_api_row(api_layout, "Custom API Key:", self.edit_custom, keywords=["custom", "personnalisé", "key", "clé", "api"])

        self.edit_custom_url = QLineEdit()
        self.edit_custom_url.setPlaceholderText("https://api.example.com/v1")
        add_api_row(api_layout, "Base URL:", self.edit_custom_url, "OpenAI-compatible base URL for custom or local endpoints", keywords=["url", "endpoint"])

        self.edit_custom_models = QLineEdit()
        self.edit_custom_models.setPlaceholderText("model-a, model-b, model-c")
        add_api_row(
            api_layout,
            "Model Name(s):",
            self.edit_custom_models,
            "Comma-separated list of model names for the custom provider dropdown",
            keywords=["model", "models", "modèle"],
        )

        self.edit_custom_label = QLineEdit()
        bind_placeholder(self.edit_custom_label, "e.g. Lab LLM, Internal Mistral (default: Custom)")
        add_api_row(
            api_layout,
            "Display Label:",
            self.edit_custom_label,
            "Display label shown for this provider in the AI chat panel",
            keywords=["label", "display", "libellé"],
        )

        # ───── Collapsible "Other cloud providers" ─────
        self.btn_toggle_providers = QToolButton()
        self.btn_toggle_providers.setCheckable(True)
        self.btn_toggle_providers.setChecked(False)
        self._update_toggle_providers_text()
        self.btn_toggle_providers.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_providers.toggled.connect(self._on_toggle_providers)
        on_language_changed(self, self._update_toggle_providers_text, slot_key="toggle_providers")
        api_layout.addWidget(self.btn_toggle_providers, alignment=Qt.AlignLeft)

        self.frame_provider_presets = QFrame()
        self.frame_provider_presets.setFrameShape(QFrame.NoFrame)
        provider_layout = QVBoxLayout(self.frame_provider_presets)
        provider_layout.setContentsMargins(10, 4, 4, 4)
        provider_layout.setSpacing(6)

        self.edit_openai = QLineEdit()
        self.edit_openai.setEchoMode(QLineEdit.Password)
        self.edit_openai.setPlaceholderText("sk-...")
        add_api_row(provider_layout, "OpenAI API Key:", self.edit_openai, is_preset=True, keywords=["openai", "gpt"])

        self.edit_anthropic = QLineEdit()
        self.edit_anthropic.setEchoMode(QLineEdit.Password)
        self.edit_anthropic.setPlaceholderText("sk-ant-...")
        add_api_row(provider_layout, "Anthropic API Key:", self.edit_anthropic, is_preset=True, keywords=["anthropic", "claude"])

        self.edit_gemini = QLineEdit()
        self.edit_gemini.setEchoMode(QLineEdit.Password)
        self.edit_gemini.setPlaceholderText("AIzaSy...")
        add_api_row(provider_layout, "Gemini API Key:", self.edit_gemini, is_preset=True, keywords=["gemini", "google"])

        self.edit_deepseek = QLineEdit()
        self.edit_deepseek.setEchoMode(QLineEdit.Password)
        self.edit_deepseek.setPlaceholderText("sk-...")
        add_api_row(provider_layout, "DeepSeek API Key:", self.edit_deepseek, is_preset=True, keywords=["deepseek"])

        self.edit_mistral = QLineEdit()
        self.edit_mistral.setEchoMode(QLineEdit.Password)
        self.edit_mistral.setPlaceholderText("...")
        add_api_row(provider_layout, "Mistral API Key:", self.edit_mistral, is_preset=True, keywords=["mistral", "codestral"])

        self.frame_provider_presets.setVisible(False)
        api_layout.addWidget(self.frame_provider_presets)

        # ───── Test Connection ─────
        test_row = QHBoxLayout()
        test_row.setContentsMargins(0, 4, 0, 0)
        test_row.setSpacing(8)

        lbl_test = QLabel()
        bind_text(lbl_test, "Test:")
        lbl_test.setFixedWidth(130)
        lbl_test.setTextInteractionFlags(Qt.TextSelectableByMouse)
        test_row.addWidget(lbl_test)

        self.cbb_test_provider = QComboBox()
        self.cbb_test_provider.setObjectName("cbb_test_provider")
        bind_combo_items(
            self.cbb_test_provider,
            [
                ("Custom", "Custom"),
                ("OpenAI", "OpenAI"),
                ("Anthropic", "Anthropic"),
                ("Gemini", "Gemini"),
                ("DeepSeek", "DeepSeek"),
                ("Mistral", "Mistral"),
                ("Ollama", "Ollama"),
            ],
        )
        bind_tooltip(self.cbb_test_provider, "Select provider to test")
        self.cbb_test_provider.setFixedWidth(115)
        test_row.addWidget(self.cbb_test_provider)

        self.btn_test_connection = QPushButton()
        bind_text(self.btn_test_connection, "Test Connection")
        self.btn_test_connection.setObjectName("btn_test_connection")
        self.btn_test_connection.setCursor(Qt.PointingHandCursor)
        test_row.addWidget(self.btn_test_connection)

        self.lbl_test_status = QLabel("")
        self.lbl_test_status.setObjectName("lbl_test_status")
        self.lbl_test_status.setStyleSheet("font-size: 11px;")
        self.lbl_test_status.setWordWrap(True)
        self.lbl_test_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        test_row.addWidget(self.lbl_test_status, 1)

        api_layout.addLayout(test_row)
        layout.addWidget(self.grp_api)

        # ───── AI Agent Behavior ─────
        self.grp_agent = QGroupBox()
        bind_title(self.grp_agent, "AI Agent Behavior")
        agent_layout = QVBoxLayout(self.grp_agent)
        agent_layout.setContentsMargins(8, 8, 8, 8)
        agent_layout.setSpacing(6)

        turns_row = QHBoxLayout()
        lbl_max_turns = QLabel()
        bind_text(lbl_max_turns, "Max agent turns:")
        lbl_max_turns.setFixedWidth(130)
        lbl_max_turns.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.spin_max_agent_turns = QSpinBox()
        self.spin_max_agent_turns.setObjectName("spin_max_agent_turns")
        self.spin_max_agent_turns.setRange(
            MSettings.MIN_AI_MAX_AGENT_TURNS,
            MSettings.MAX_AI_MAX_AGENT_TURNS,
        )
        self.spin_max_agent_turns.setSingleStep(10)
        self.spin_max_agent_turns.setValue(MSettings.DEFAULT_AI_MAX_AGENT_TURNS)
        turns_tooltip = "Maximum number of tool-calling turns allowed per AI chat request (50–1000)."
        bind_tooltip(lbl_max_turns, turns_tooltip)
        bind_tooltip(self.spin_max_agent_turns, turns_tooltip)
        turns_row.addWidget(lbl_max_turns)
        turns_row.addWidget(self.spin_max_agent_turns)
        turns_row.addStretch()
        agent_layout.addLayout(turns_row)
        self._searchable_rows.append(
            (
                [
                    "max agent turns:",
                    tr("Max agent turns:").lower(),
                    turns_tooltip.lower(),
                    tr(turns_tooltip).lower(),
                    "turns",
                    "loop",
                    "max",
                    "agent",
                    "tours",
                    "boucle",
                    "schritte",
                    "шаги",
                    "轮次",
                ],
                lbl_max_turns,
                False,
            )
        )

        self.lbl_max_turns_hint = QLabel()
        bind_text(
            self.lbl_max_turns_hint,
            "Controls how many sequential tool-calling steps the integrated AI Chat can perform in a single request (range: 50–1000, default: 200).",
        )
        self.lbl_max_turns_hint.setStyleSheet(
            f"color: {current_tokens().text_muted}; font-size: 11px;"
        )
        self.lbl_max_turns_hint.setWordWrap(True)
        self.lbl_max_turns_hint.setTextInteractionFlags(Qt.TextSelectableByMouse)
        agent_layout.addWidget(self.lbl_max_turns_hint)
        layout.addWidget(self.grp_agent)

        # ───── Local MCP Server ─────
        self.grp_mcp = QGroupBox()
        bind_title(self.grp_mcp, "Local MCP Server")
        mcp_layout = QVBoxLayout(self.grp_mcp)
        mcp_layout.setContentsMargins(8, 8, 8, 8)
        mcp_layout.setSpacing(6)

        self.chk_mcp_enabled = QCheckBox()
        bind_text(self.chk_mcp_enabled, "Enable local Model Context Protocol (MCP) endpoint")
        bind_tooltip(
            self.chk_mcp_enabled,
            "Expose the running SPECTROview session to MCP clients on this computer only.",
        )
        mcp_layout.addWidget(self.chk_mcp_enabled)

        mcp_row = QHBoxLayout()
        lbl_port = QLabel()
        bind_text(lbl_port, "Port:")
        mcp_row.addWidget(lbl_port)
        self.spin_mcp_port = QSpinBox()
        self.spin_mcp_port.setRange(1024, 65535)
        self.spin_mcp_port.setValue(8765)
        mcp_row.addWidget(self.spin_mcp_port)
        mcp_row.addStretch()
        mcp_layout.addLayout(mcp_row)

        self.lbl_mcp_endpoint = QLabel()
        self._update_mcp_endpoint_label(self.spin_mcp_port.value())
        self.lbl_mcp_endpoint.setStyleSheet(f"color: {current_tokens().text_muted}; font-size: 11px;")
        self.lbl_mcp_endpoint.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.spin_mcp_port.valueChanged.connect(self._update_mcp_endpoint_label)
        on_language_changed(
            self,
            lambda: self._update_mcp_endpoint_label(self.spin_mcp_port.value()),
            slot_key="mcp_endpoint",
        )
        mcp_layout.addWidget(self.lbl_mcp_endpoint)
        layout.addWidget(self.grp_mcp)

        layout.addSpacerItem(QSpacerItem(20, 10, QSizePolicy.Minimum, QSizePolicy.Expanding))

        self._scroll.setWidget(container)
        outer_layout.addWidget(self._scroll)

    def _update_mcp_endpoint_label(self, port: int) -> None:
        self.lbl_mcp_endpoint.setText(
            tr("Endpoint: {url}", url=f"http://127.0.0.1:{port}/mcp")
        )

    def _update_toggle_providers_text(self) -> None:
        checked = self.btn_toggle_providers.isChecked()
        arrow = "▾" if checked else "▸"
        self.btn_toggle_providers.setText(
            f"{arrow} {tr('Other cloud providers:')}"
        )

    def _on_toggle_providers(self, checked: bool) -> None:
        self.frame_provider_presets.setVisible(checked)
        self._update_toggle_providers_text()

    def apply_settings(self, data: dict) -> None:
        self.edit_openai.setText(data.get("api_key_OpenAI", ""))
        self.edit_anthropic.setText(data.get("api_key_Anthropic", ""))
        self.edit_gemini.setText(data.get("api_key_Gemini", ""))
        self.edit_deepseek.setText(data.get("api_key_DeepSeek", ""))
        self.edit_mistral.setText(data.get("api_key_Mistral", ""))
        self.edit_custom.setText(data.get("api_key_Custom", ""))
        self.edit_custom_url.setText(data.get("custom_base_url", ""))
        self.edit_custom_models.setText(data.get("custom_models", ""))
        self.edit_custom_label.setText(data.get("custom_label", ""))
        self.chk_mcp_enabled.setChecked(data.get("mcp_enabled", False))
        self.spin_mcp_port.setValue(data.get("mcp_port", 8765))
        self.spin_max_agent_turns.setValue(
            MSettings._clamp_ai_max_agent_turns(
                data.get("max_agent_turns", MSettings.DEFAULT_AI_MAX_AGENT_TURNS)
            )
        )

    def get_settings(self) -> dict:
        return {
            "api_key_OpenAI": self.edit_openai.text().strip(),
            "api_key_Anthropic": self.edit_anthropic.text().strip(),
            "api_key_Gemini": self.edit_gemini.text().strip(),
            "api_key_DeepSeek": self.edit_deepseek.text().strip(),
            "api_key_Mistral": self.edit_mistral.text().strip(),
            "api_key_Custom": self.edit_custom.text().strip(),
            "custom_base_url": self.edit_custom_url.text().strip(),
            "custom_models": self.edit_custom_models.text().strip(),
            "custom_label": self.edit_custom_label.text().strip(),
            "max_agent_turns": self.spin_max_agent_turns.value(),
            "mcp_enabled": self.chk_mcp_enabled.isChecked(),
            "mcp_port": self.spin_mcp_port.value(),
        }

    # ───── Search Highlighting & Scrolling ─────
    def highlight_search(self, query: str) -> None:
        """Highlight matching options/groupboxes and scroll first match into view."""
        q = query.strip().lower()

        # Clear existing styles
        self.grp_api.setStyleSheet("")
        self.grp_agent.setStyleSheet("")
        self.grp_mcp.setStyleSheet("")
        for _terms, lbl, _is_p in self._searchable_rows:
            lbl.setStyleSheet("")

        if not q:
            return

        first_match: Optional[QWidget] = None

        # Check AI Agent behavior
        agent_terms = ["turns", "loop", "max", "agent", "tours", "boucle", "schritte", "шаги", "轮次"]
        if any(term in q or q in term for term in agent_terms):
            self.grp_agent.setStyleSheet(_highlight_group_style())
            first_match = self.grp_agent

        # Check MCP server
        mcp_terms = ["mcp", "server", "serveur", "port", "endpoint", "protocol", "protocole"]
        if any(term in q or q in term for term in mcp_terms):
            self.grp_mcp.setStyleSheet(_highlight_group_style())
            if first_match is None:
                first_match = self.grp_mcp

        # Check rows
        for terms, lbl, is_preset in self._searchable_rows:
            if any(q in t or t in q for t in terms):
                if is_preset and not self.btn_toggle_providers.isChecked():
                    self.btn_toggle_providers.setChecked(True)
                lbl.setStyleSheet(_highlight_label_style())
                if first_match is None:
                    first_match = lbl

        if first_match:
            self._scroll.ensureWidgetVisible(first_match, 0, 30)

    def refresh_theme_styles(self) -> None:
        """Re-apply token-based label styling after a live theme change."""
        muted = current_tokens().text_muted
        self._lbl_vault_note.setStyleSheet(
            f"color: {muted}; font-size: 11px; font-style: italic; margin-bottom: 4px;"
        )
        self.lbl_max_turns_hint.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.lbl_mcp_endpoint.setStyleSheet(f"color: {muted}; font-size: 11px;")
