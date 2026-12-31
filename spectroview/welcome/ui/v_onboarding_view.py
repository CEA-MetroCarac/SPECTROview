# spectroview/welcome/ui/v_onboarding_view.py
"""5-step guided onboarding wizard with left progress rail and live preview."""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from spectroview import ICON_DIR, VERSION
from spectroview.i18n import (
    SUPPORTED_LANGUAGES,
    bind_combo_items,
    bind_placeholder,
    bind_text,
    combo_data_or_text,
    get_language,
    normalize_language,
    on_language_changed,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.settings.m_settings import BUILTIN_PEAK_PROFILES
from spectroview.view.theme import (
    Icons,
    THEME_TOKENS,
    current_tokens,
    normalize_theme_key,
)

_STEP_OPTIONAL_INDICES = frozenset({2, 3})
_STEP_COUNT = 5

_THEME_CARDS: tuple[tuple[str, str], ...] = (
    ("dark", "Modern Dark"),
    ("gray", "Modern Gray"),
    ("light", "Modern Light"),
    ("classic_dark", "Classic Dark"),
    ("classic_light", "Classic Light"),
)

_WORKING_SUBFOLDER_DOCS: tuple[tuple[str, str], ...] = (
    ("fit_model/", "Saved peak fitting models"),
    ("peak_profile/", "Global peak limit profiles"),
    ("plot_recipe/", "Graph plot recipes"),
    ("plot_style/", "Custom style templates"),
    ("ai_chat_history/", "AI conversation logs"),
    ("skills/", "Personalized AI skills"),
    ("stt_model/", "Offline TinyASR models"),
    ("template/", "General templates & config.json"),
)


def _step_title(index: int) -> str:
    if index == 0:
        return tr("Welcome & Appearance")
    if index == 1:
        return tr("Working Folder & Updates")
    if index == 2:
        return tr("Fitting & Plot Defaults")
    if index == 3:
        return tr("AI Assistant & Voice")
    return tr("Ready to Start")


def _theme_display_name(key: str) -> str:
    if key == "dark":
        return tr("Modern Dark")
    if key == "gray":
        return tr("Modern Gray")
    if key == "light":
        return tr("Modern Light")
    if key == "classic_dark":
        return tr("Classic Dark")
    return tr("Classic Light")


class _OnboardingStepDelegate(QStyledItemDelegate):
    """Paints left-rail stepper rows with active pill, number badge, or checkmark."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._completed: set[int] = set()

    def set_completed_steps(self, completed: set[int]) -> None:
        self._completed = set(completed)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        painter.save()
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            rect = option.rect
            row = index.row()
            is_selected = bool(option.state & QStyle.State_Selected)
            is_hover = bool(option.state & QStyle.State_MouseOver)
            is_done = row in self._completed
            is_optional = row in _STEP_OPTIONAL_INDICES

            t = current_tokens()
            accent_col = QColor(t.accent)
            success_col = QColor(t.success)
            text_primary = QColor(t.text_primary)
            text_secondary = QColor(t.text_secondary)
            text_muted = QColor(t.text_muted)
            border_col = QColor(t.border)
            elevated_bg = QColor(t.surface_elevated)

            bg_rect = rect.adjusted(4, 2, -4, -2)
            if is_selected:
                painter.setPen(QPen(border_col, 1))
                painter.setBrush(elevated_bg)
                painter.drawRoundedRect(bg_rect, 7, 7)

                pill_rect = QRectF(rect.left() + 6, rect.center().y() - 10, 3.5, 20)
                painter.setPen(Qt.NoPen)
                painter.setBrush(accent_col)
                painter.drawRoundedRect(pill_rect, 1.75, 1.75)
            elif is_hover:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(255, 255, 255, 16) if t.is_dark else QColor(0, 0, 0, 10))
                painter.drawRoundedRect(bg_rect, 7, 7)

            # Circular badge (number or checkmark)
            badge_size = 22
            badge_rect = QRectF(
                rect.left() + 12,
                rect.center().y() - badge_size / 2,
                badge_size,
                badge_size,
            )
            if is_done and not is_selected:
                painter.setPen(Qt.NoPen)
                painter.setBrush(success_col)
                painter.drawEllipse(badge_rect)
                painter.setPen(QColor("#FFFFFF"))
                badge_font = option.font
                badge_font.setPointSize(9)
                badge_font.setBold(True)
                painter.setFont(badge_font)
                painter.drawText(badge_rect, Qt.AlignCenter, "✓")
            elif is_selected:
                painter.setPen(Qt.NoPen)
                painter.setBrush(accent_col)
                painter.drawEllipse(badge_rect)
                painter.setPen(QColor("#FFFFFF"))
                badge_font = option.font
                badge_font.setPointSize(9)
                badge_font.setBold(True)
                painter.setFont(badge_font)
                painter.drawText(badge_rect, Qt.AlignCenter, str(row + 1))
            else:
                painter.setPen(QPen(border_col, 1.2))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(badge_rect)
                painter.setPen(text_secondary)
                badge_font = option.font
                badge_font.setPointSize(9)
                badge_font.setBold(False)
                painter.setFont(badge_font)
                painter.drawText(badge_rect, Qt.AlignCenter, str(row + 1))

            text_x = rect.left() + 42
            text_w = max(40, rect.right() - text_x - 8)
            title_text = str(index.data(Qt.DisplayRole) or "")

            title_font = option.font
            title_font.setPointSize(9)
            title_font.setBold(is_selected)
            painter.setFont(title_font)
            painter.setPen(text_primary if is_selected else text_secondary)
            elided_title = painter.fontMetrics().elidedText(
                title_text, Qt.TextElideMode.ElideRight, text_w
            )

            if is_optional:
                title_rect = QRect(text_x, rect.top() + 7, text_w, 20)
                sub_rect = QRect(text_x, rect.top() + 25, text_w, 16)
                painter.drawText(title_rect, Qt.AlignVCenter | Qt.AlignLeft, elided_title)
                sub_font = option.font
                sub_font.setPointSize(8)
                sub_font.setBold(False)
                painter.setFont(sub_font)
                painter.setPen(text_muted)
                painter.drawText(sub_rect, Qt.AlignVCenter | Qt.AlignLeft, tr("Optional"))
            else:
                title_rect = QRect(text_x, rect.top(), text_w, rect.height())
                painter.drawText(title_rect, Qt.AlignVCenter | Qt.AlignLeft, elided_title)
        finally:
            painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        w = option.rect.width() if option.rect.width() > 0 else 200
        return QSize(w, 48)


class _ThemeSwatchCard(QFrame):
    """Clickable theme preview swatch rendered using real ``ThemeTokens`` colors."""

    selected = Signal(str)

    def __init__(self, theme_key: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme_key = theme_key
        self._is_active = False
        self.setObjectName(f"themeSwatch_{theme_key}")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumWidth(72)
        self.setMinimumHeight(68)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 5, 4, 5)
        layout.setSpacing(4)

        self._preview = QFrame()
        self._preview.setFixedHeight(38)
        prev_tok = THEME_TOKENS[theme_key]
        prev_layout = QHBoxLayout(self._preview)
        prev_layout.setContentsMargins(4, 4, 4, 4)
        prev_layout.setSpacing(3)

        rail = QFrame()
        rail.setFixedWidth(12)
        rail.setStyleSheet(
            f"background-color: {prev_tok.sidebar_bg}; border: none; border-radius: 2px;"
        )
        prev_layout.addWidget(rail)

        canvas = QFrame()
        canvas.setStyleSheet(
            f"background-color: {prev_tok.surface}; border: 1px solid {prev_tok.border}; border-radius: 2px;"
        )
        c_layout = QVBoxLayout(canvas)
        c_layout.setContentsMargins(4, 6, 4, 4)
        c_layout.setSpacing(3)
        bar_accent = QFrame()
        bar_accent.setFixedHeight(4)
        bar_accent.setStyleSheet(f"background-color: {prev_tok.accent}; border: none; border-radius: 2px;")
        bar_text = QFrame()
        bar_text.setFixedHeight(3)
        bar_text.setStyleSheet(f"background-color: {prev_tok.text_muted}; border: none; border-radius: 1px;")
        c_layout.addWidget(bar_accent)
        c_layout.addWidget(bar_text)
        c_layout.addStretch(1)
        prev_layout.addWidget(canvas, 1)

        self._preview.setStyleSheet(
            f"background-color: {prev_tok.background}; border: 1px solid {prev_tok.border}; border-radius: 5px;"
        )
        layout.addWidget(self._preview)

        self._lbl_name = QLabel()
        self._lbl_name.setAlignment(Qt.AlignCenter)
        self._lbl_name.setWordWrap(True)
        layout.addWidget(self._lbl_name)

        self.retranslate()
        self.refresh_theme_styles()

    def set_active(self, active: bool) -> None:
        self._is_active = bool(active)
        self.refresh_theme_styles()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.theme_key)
            event.accept()
            return
        super().mousePressEvent(event)

    def retranslate(self) -> None:
        self._lbl_name.setText(_theme_display_name(self.theme_key))

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        border_color = tok.accent if self._is_active else tok.border
        border_w = 2 if self._is_active else 1
        bg_color = tok.accent_tint if self._is_active else tok.surface
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f" background-color: {bg_color};"
            f" border: {border_w}px solid {border_color};"
            f" border-radius: 8px; }}"
        )
        self._lbl_name.setStyleSheet(
            f"color: {tok.text_primary if self._is_active else tok.text_secondary};"
            f" font-size: 10px; font-weight: {'700' if self._is_active else '500'}; border: none;"
        )


class _PeakProfileCard(QFrame):
    """Clickable technique preset card derived from ``BUILTIN_PEAK_PROFILES``."""

    selected = Signal(str)

    def __init__(
        self,
        profile_name: str,
        bounds: dict[str, float],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.profile_name = profile_name
        self._bounds = dict(bounds)
        self._is_active = False
        safe_id = "".join(ch if (ch.isascii() and ch.isalnum()) else "_" for ch in profile_name)
        self.setObjectName(f"peakProfileCard_{safe_id}")
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)

        top_row = QHBoxLayout()
        self._lbl_title = QLabel(profile_name)
        top_row.addWidget(self._lbl_title)
        top_row.addStretch(1)
        self._lbl_check = QLabel("✓")
        self._lbl_check.setVisible(False)
        top_row.addWidget(self._lbl_check)
        layout.addLayout(top_row)

        self._lbl_meta = QLabel()
        self._lbl_meta.setWordWrap(True)
        layout.addWidget(self._lbl_meta)

        self.retranslate()
        self.refresh_theme_styles()

    def set_active(self, active: bool) -> None:
        self._is_active = bool(active)
        self._lbl_check.setVisible(self._is_active)
        self.refresh_theme_styles()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.profile_name)
            event.accept()
            return
        super().mousePressEvent(event)

    def retranslate(self) -> None:
        b = self._bounds
        self._lbl_meta.setText(
            tr(
                "Max shift: {shift}  ·  FWHM: {min_fwhm}–{max_fwhm}  ·  Default: {default_fwhm}",
                shift=b["maxshift"],
                min_fwhm=b["minfwhm"],
                max_fwhm=b["maxfwhm"],
                default_fwhm=b["default_fwhm"],
            )
        )

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        border_color = tok.accent if self._is_active else tok.border
        border_w = 2 if self._is_active else 1
        bg = tok.accent_tint if self._is_active else tok.surface
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f" background-color: {bg};"
            f" border: {border_w}px solid {border_color};"
            f" border-radius: 8px; }}"
        )
        self._lbl_title.setStyleSheet(
            f"color: {tok.text_primary}; font-size: 13px; font-weight: 700; border: none;"
        )
        self._lbl_check.setStyleSheet(
            f"color: {tok.accent}; font-size: 14px; font-weight: 700; border: none;"
        )
        self._lbl_meta.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 11px; border: none;"
        )


def _wrap_scroll(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    return scroll


class VOnboardingView(QWidget):
    """5-step left-rail onboarding wizard reusable for first run and Setup Guide."""

    theme_preview_requested = Signal(str)
    language_preview_requested = Signal(str)
    working_folder_selected = Signal(str)
    test_connection_requested = Signal(str, str, str, str)
    step_changed = Signal(int)
    finish_requested = Signal(dict)
    skip_requested = Signal()
    quick_action_requested = Signal(dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._selected_theme = "gray"
        self._selected_peak_profile = "Raman (cm⁻¹)"
        self._visited_steps: set[int] = {0}
        self._completed_steps: set[int] = set()
        self._restored_config_notice = False
        self._theme_swatches: dict[str, _ThemeSwatchCard] = {}
        self._profile_cards: dict[str, _PeakProfileCard] = {}
        self._capability_cards: list[tuple[QFrame, QLabel, QLabel, QLabel, str]] = []
        self._subfolder_labels: list[tuple[QLabel, QLabel, str, str]] = []
        self._summary_rows: dict[str, tuple[QLabel, QLabel]] = {}
        self._ai_badges: list[QLabel] = []

        self._build_ui()
        self._apply_ai_provider_visibility()
        self.go_to_step(0)
        self.refresh_theme_styles()
        on_language_changed(self, self._retranslate_dynamic, slot_key="onboarding_dynamic")

    # ── UI Construction ───────────────────────────────────────────────────
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        split = QHBoxLayout()
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)

        # ── Left Progress Rail ────────────────────────────────────────────
        self._rail = QFrame(self)
        self._rail.setObjectName("onboardingRail")
        self._rail.setFixedWidth(238)
        rail_layout = QVBoxLayout(self._rail)
        rail_layout.setContentsMargins(10, 16, 10, 14)
        rail_layout.setSpacing(10)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        lbl_logo = QLabel()
        logo_path = os.path.join(ICON_DIR, "logo_spectroview.png")
        if os.path.isfile(logo_path):
            lbl_logo.setPixmap(
                QPixmap(logo_path).scaled(36, 36, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        brand_row.addWidget(lbl_logo)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        self._lbl_brand = QLabel("SPECTROview")
        brand_col.addWidget(self._lbl_brand)
        self._lbl_brand_ver = QLabel(f"v{VERSION}")
        brand_col.addWidget(self._lbl_brand_ver)
        brand_row.addLayout(brand_col, 1)
        rail_layout.addLayout(brand_row)

        self._rail_divider = QFrame()
        self._rail_divider.setFrameShape(QFrame.HLine)
        rail_layout.addWidget(self._rail_divider)

        self._step_delegate = _OnboardingStepDelegate(self)
        self._nav_list = QListWidget()
        self._nav_list.setFrameShape(QFrame.NoFrame)
        self._nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._nav_list.setItemDelegate(self._step_delegate)
        for idx in range(_STEP_COUNT):
            self._nav_list.addItem(QListWidgetItem(_step_title(idx)))
        self._nav_list.currentRowChanged.connect(self._on_nav_row_changed)
        rail_layout.addWidget(self._nav_list, 1)

        self._lbl_progress = QLabel()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, _STEP_COUNT)
        self._progress_bar.setValue(1)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedHeight(6)
        rail_layout.addWidget(self._lbl_progress)
        rail_layout.addWidget(self._progress_bar)

        split.addWidget(self._rail)

        v_div = QFrame()
        v_div.setFrameShape(QFrame.VLine)
        split.addWidget(v_div)

        # ── Right Step Pages ──────────────────────────────────────────────
        self._stack = QStackedWidget(self)
        self._stack.addWidget(self._build_step_welcome())
        self._stack.addWidget(self._build_step_working_folder())
        self._stack.addWidget(self._build_step_fitting_defaults())
        self._stack.addWidget(self._build_step_ai_voice())
        self._stack.addWidget(self._build_step_ready())
        split.addWidget(self._stack, 1)

        outer.addLayout(split, 1)

        # ── Footer Action Bar ─────────────────────────────────────────────
        f_div = QFrame()
        f_div.setFrameShape(QFrame.HLine)
        outer.addWidget(f_div)

        footer = QWidget(self)
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(18, 12, 18, 12)
        f_layout.setSpacing(8)

        self.btn_skip_setup = QPushButton()
        bind_text(self.btn_skip_setup, "Skip Setup")
        self.btn_skip_setup.setProperty("variant", "ghost")
        self.btn_skip_setup.setCursor(Qt.PointingHandCursor)
        self.btn_skip_setup.clicked.connect(self.skip_requested.emit)
        f_layout.addWidget(self.btn_skip_setup)

        f_layout.addStretch(1)

        self.btn_back = QPushButton()
        bind_text(self.btn_back, "Back")
        self.btn_back.setCursor(Qt.PointingHandCursor)
        self.btn_back.setMinimumWidth(84)
        self.btn_back.clicked.connect(self._go_back)
        f_layout.addWidget(self.btn_back)

        self.btn_skip_step = QPushButton()
        bind_text(self.btn_skip_step, "Skip Step")
        self.btn_skip_step.setProperty("variant", "ghost")
        self.btn_skip_step.setCursor(Qt.PointingHandCursor)
        self.btn_skip_step.clicked.connect(self._go_next)
        f_layout.addWidget(self.btn_skip_step)

        self.btn_next = QPushButton()
        self.btn_next.setProperty("variant", "primary")
        self.btn_next.setCursor(Qt.PointingHandCursor)
        self.btn_next.setMinimumWidth(148)
        self.btn_next.setMinimumHeight(34)
        self.btn_next.clicked.connect(self._on_next_clicked)
        f_layout.addWidget(self.btn_next)

        outer.addWidget(footer)

    # ── Step 1: Welcome & Appearance ──────────────────────────────────────
    def _build_step_welcome(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(12)

        self._s1_title = QLabel()
        bind_text(self._s1_title, "Welcome to SPECTROview")
        layout.addWidget(self._s1_title)

        self._s1_subtitle = QLabel()
        self._s1_subtitle.setWordWrap(True)
        bind_text(
            self._s1_subtitle,
            "Let's tailor your workspace in about a minute. Every choice can be changed later in Settings.",
        )
        layout.addWidget(self._s1_subtitle)

        # 3 Capability Cards
        caps_row = QHBoxLayout()
        caps_row.setSpacing(8)
        caps_spec = (
            ("spectrum_1d", "Spectra & VBF", "Preprocess 1D spectra and batch-fit peaks using vectorized Levenberg-Marquardt."),
            ("wafer_map", "Maps & MVA", "Explore hyperspectral 2D/wafer maps, RGB Live Maps, CLS, PCA, and NMF."),
            ("sparkles", "Graphs & AI", "Build publication Matplotlib figures and analyze datasets with AI Chat and MCP."),
        )
        for icon_key, title_key, desc_key in caps_spec:
            card = QFrame()
            card.setObjectName(f"capCard_{icon_key}")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 9, 10, 9)
            c_lay.setSpacing(4)
            lbl_icon = QLabel()
            lbl_t = QLabel()
            bind_text(lbl_t, title_key)
            lbl_d = QLabel()
            lbl_d.setWordWrap(True)
            bind_text(lbl_d, desc_key)
            c_lay.addWidget(lbl_icon)
            c_lay.addWidget(lbl_t)
            c_lay.addWidget(lbl_d, 1)
            caps_row.addWidget(card, 1)
            self._capability_cards.append((card, lbl_icon, lbl_t, lbl_d, icon_key))
        layout.addLayout(caps_row)

        # Language Selector
        lang_row = QHBoxLayout()
        lang_row.setSpacing(10)
        self._lbl_lang = QLabel()
        bind_text(self._lbl_lang, "Interface language:")
        self._lbl_lang.setMinimumWidth(140)
        lang_row.addWidget(self._lbl_lang)

        self.cbb_language = QComboBox()
        for code, label in SUPPORTED_LANGUAGES:
            self.cbb_language.addItem(label, code)
        self.cbb_language.currentIndexChanged.connect(self._on_language_changed)
        lang_row.addWidget(self.cbb_language, 1)
        layout.addLayout(lang_row)

        # Theme Swatches
        self._lbl_theme = QLabel()
        bind_text(self._lbl_theme, "Interface theme:")
        layout.addWidget(self._lbl_theme)

        swatch_row = QHBoxLayout()
        swatch_row.setSpacing(6)
        for key, _label in _THEME_CARDS:
            swatch = _ThemeSwatchCard(key, page)
            swatch.selected.connect(self._on_theme_swatch_clicked)
            self._theme_swatches[key] = swatch
            swatch_row.addWidget(swatch, 1)
        layout.addLayout(swatch_row)

        layout.addStretch(1)
        return _wrap_scroll(page)

    # ── Step 2: Working Folder & Updates ──────────────────────────────────
    def _build_step_working_folder(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(12)

        self._s2_title = QLabel()
        bind_text(self._s2_title, "Working Folder & Updates")
        layout.addWidget(self._s2_title)

        self._s2_desc = QLabel()
        self._s2_desc.setWordWrap(True)
        bind_text(
            self._s2_desc,
            "Choose a single root folder to store your models, peak profiles, recipes, styles, AI chat history, skills, and portable configuration backup.",
        )
        layout.addWidget(self._s2_desc)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        self.btn_browse_folder = QPushButton()
        bind_text(self.btn_browse_folder, "Browse")
        self.btn_browse_folder.setIcon(Icons.folder(size=15))
        self.btn_browse_folder.setCursor(Qt.PointingHandCursor)
        self.btn_browse_folder.setMinimumWidth(96)
        self.btn_browse_folder.clicked.connect(self._on_browse_working_folder)

        self.le_working_folder = QLineEdit()
        bind_placeholder(
            self.le_working_folder,
            "Select a folder to store models, recipes, styles, and chat history...",
        )
        self.le_working_folder.textChanged.connect(lambda *_: self._refresh_summary())

        self.btn_open_folder = QPushButton()
        bind_text(self.btn_open_folder, "Open")
        self.btn_open_folder.setIcon(Icons.open(size=15))
        self.btn_open_folder.setCursor(Qt.PointingHandCursor)
        self.btn_open_folder.clicked.connect(self._on_open_working_folder)

        folder_row.addWidget(self.btn_browse_folder)
        folder_row.addWidget(self.le_working_folder, 1)
        folder_row.addWidget(self.btn_open_folder)
        layout.addLayout(folder_row)

        self.lbl_config_restored = QLabel()
        self.lbl_config_restored.setWordWrap(True)
        bind_text(
            self.lbl_config_restored,
            "Existing config.json detected — your saved preferences have been restored automatically.",
        )
        self.lbl_config_restored.setVisible(False)
        layout.addWidget(self.lbl_config_restored)

        # Subfolder grid
        self._subfolders_card = QFrame()
        self._subfolders_card.setObjectName("subfoldersCard")
        grid = QGridLayout(self._subfolders_card)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        for idx, (sub_name, desc_key) in enumerate(_WORKING_SUBFOLDER_DOCS):
            lbl_name = QLabel(sub_name)
            lbl_desc = QLabel()
            bind_text(lbl_desc, desc_key)
            r = idx % 4
            c = (idx // 4) * 2
            grid.addWidget(lbl_name, r, c)
            grid.addWidget(lbl_desc, r, c + 1)
            self._subfolder_labels.append((lbl_name, lbl_desc, sub_name, desc_key))
        layout.addWidget(self._subfolders_card)

        self._s2_updates_title = QLabel()
        bind_text(self._s2_updates_title, "Updates & Release Highlights")
        layout.addWidget(self._s2_updates_title)

        self.chk_check_updates = QCheckBox()
        bind_text(self.chk_check_updates, "Check for updates automatically on application startup")
        self.chk_check_updates.setChecked(True)
        layout.addWidget(self.chk_check_updates)

        self.chk_show_whats_new = QCheckBox()
        bind_text(self.chk_show_whats_new, "Show What's New highlights after updates")
        self.chk_show_whats_new.setChecked(True)
        layout.addWidget(self.chk_show_whats_new)

        layout.addStretch(1)
        return _wrap_scroll(page)

    # ── Step 3: Fitting & Plot Defaults (Optional) ────────────────────────
    def _build_step_fitting_defaults(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(12)

        self._s3_title = QLabel()
        bind_text(self._s3_title, "Fitting & Plot Defaults")
        layout.addWidget(self._s3_title)

        self._s3_desc = QLabel()
        self._s3_desc.setWordWrap(True)
        bind_text(
            self._s3_desc,
            "Pick the technique preset that best matches your measurements to initialize global peak limits. You can skip this step and adjust them anytime in Settings.",
        )
        layout.addWidget(self._s3_desc)

        grid = QGridLayout()
        grid.setSpacing(10)
        for idx, (name, bounds) in enumerate(BUILTIN_PEAK_PROFILES.items()):
            card = _PeakProfileCard(name, bounds, page)
            card.selected.connect(self._on_peak_profile_selected)
            self._profile_cards[name] = card
            grid.addWidget(card, idx // 2, idx % 2)
        layout.addLayout(grid)

        self.chk_fit_negative = QCheckBox()
        bind_text(self.chk_fit_negative, "Fit Negative Peaks (absorption/dips)")
        layout.addWidget(self.chk_fit_negative)

        bg_row = QHBoxLayout()
        bg_row.setSpacing(10)
        self._lbl_plot_bg = QLabel()
        bind_text(self._lbl_plot_bg, "Default plot background:")
        self._lbl_plot_bg.setMinimumWidth(160)
        bg_row.addWidget(self._lbl_plot_bg)

        self.cbb_plot_bg = QComboBox()
        bind_combo_items(
            self.cbb_plot_bg,
            [
                ("Light Mode", "Light Mode"),
                ("Gray Mode", "Gray Mode"),
                ("Dark Mode", "Dark Mode"),
            ],
        )
        bg_row.addWidget(self.cbb_plot_bg, 1)
        layout.addLayout(bg_row)

        layout.addStretch(1)
        return _wrap_scroll(page)

    # ── Step 4: AI Assistant & Voice (Optional) ───────────────────────────
    def _build_step_ai_voice(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 22, 28, 18)
        layout.setSpacing(12)

        self._s4_title = QLabel()
        bind_text(self._s4_title, "AI Assistant & Voice Dictation")
        layout.addWidget(self._s4_title)

        self._s4_desc = QLabel()
        self._s4_desc.setWordWrap(True)
        bind_text(
            self._s4_desc,
            "Optional: configure an AI provider for natural-language spectral analysis, plotting, and automation. Everything else works without an API key.",
        )
        layout.addWidget(self._s4_desc)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(8)
        for badge_key in ("AI Data Chat", "Local MCP", "Offline TinyASR Voice"):
            lbl = QLabel()
            bind_text(lbl, badge_key)
            badge_row.addWidget(lbl)
            self._ai_badges.append(lbl)
        badge_row.addStretch(1)
        layout.addLayout(badge_row)

        prov_row = QHBoxLayout()
        prov_row.setSpacing(10)
        self._lbl_ai_provider = QLabel()
        bind_text(self._lbl_ai_provider, "Provider:")
        self._lbl_ai_provider.setFixedWidth(120)
        prov_row.addWidget(self._lbl_ai_provider)

        self.cbb_ai_provider = QComboBox()
        bind_combo_items(
            self.cbb_ai_provider,
            [
                ("Custom", "Custom"),
                ("Ollama", "Ollama"),
                ("OpenAI", "OpenAI"),
                ("Anthropic", "Anthropic"),
                ("Gemini", "Gemini"),
                ("DeepSeek", "DeepSeek"),
                ("Mistral", "Mistral"),
            ],
        )
        self.cbb_ai_provider.currentIndexChanged.connect(self._on_ai_provider_changed)
        prov_row.addWidget(self.cbb_ai_provider, 1)
        layout.addLayout(prov_row)

        self._ai_key_row_widget = QWidget()
        key_lay = QHBoxLayout(self._ai_key_row_widget)
        key_lay.setContentsMargins(0, 0, 0, 0)
        key_lay.setSpacing(10)
        lbl_key = QLabel()
        bind_text(lbl_key, "API Key:")
        lbl_key.setFixedWidth(120)
        self.edit_ai_key = QLineEdit()
        self.edit_ai_key.setEchoMode(QLineEdit.Password)
        bind_placeholder(self.edit_ai_key, "Optional API key (stored privately)")
        key_lay.addWidget(lbl_key)
        key_lay.addWidget(self.edit_ai_key, 1)
        layout.addWidget(self._ai_key_row_widget)

        self._ai_url_row_widget = QWidget()
        url_lay = QHBoxLayout(self._ai_url_row_widget)
        url_lay.setContentsMargins(0, 0, 0, 0)
        url_lay.setSpacing(10)
        lbl_url = QLabel()
        bind_text(lbl_url, "Base URL:")
        lbl_url.setFixedWidth(120)
        self.edit_ai_url = QLineEdit()
        self.edit_ai_url.setPlaceholderText("https://api.example.com/v1")
        url_lay.addWidget(lbl_url)
        url_lay.addWidget(self.edit_ai_url, 1)
        layout.addWidget(self._ai_url_row_widget)

        self._ai_models_row_widget = QWidget()
        mod_lay = QHBoxLayout(self._ai_models_row_widget)
        mod_lay.setContentsMargins(0, 0, 0, 0)
        mod_lay.setSpacing(10)
        lbl_mod = QLabel()
        bind_text(lbl_mod, "Model Name(s):")
        lbl_mod.setFixedWidth(120)
        self.edit_ai_models = QLineEdit()
        self.edit_ai_models.setPlaceholderText("model-a, model-b, model-c")
        mod_lay.addWidget(lbl_mod)
        mod_lay.addWidget(self.edit_ai_models, 1)
        layout.addWidget(self._ai_models_row_widget)

        self._ai_label_row_widget = QWidget()
        lbl_lay = QHBoxLayout(self._ai_label_row_widget)
        lbl_lay.setContentsMargins(0, 0, 0, 0)
        lbl_lay.setSpacing(10)
        lbl_dl = QLabel()
        bind_text(lbl_dl, "Display Label:")
        lbl_dl.setFixedWidth(120)
        self.edit_ai_label = QLineEdit()
        bind_placeholder(self.edit_ai_label, "e.g. Lab LLM, Internal Mistral (default: Custom)")
        lbl_lay.addWidget(lbl_dl)
        lbl_lay.addWidget(self.edit_ai_label, 1)
        layout.addWidget(self._ai_label_row_widget)

        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        self.btn_test_ai = QPushButton()
        bind_text(self.btn_test_ai, "Test Connection")
        self.btn_test_ai.setCursor(Qt.PointingHandCursor)
        self.btn_test_ai.clicked.connect(self._on_test_connection_clicked)
        self.lbl_ai_test_status = QLabel("")
        self.lbl_ai_test_status.setWordWrap(True)
        test_row.addWidget(self.btn_test_ai)
        test_row.addWidget(self.lbl_ai_test_status, 1)
        layout.addLayout(test_row)

        self._lbl_vault_note = QLabel()
        self._lbl_vault_note.setWordWrap(True)
        bind_text(
            self._lbl_vault_note,
            "🔒 API keys are securely stored in the system credential vault and excluded from config backups.",
        )
        layout.addWidget(self._lbl_vault_note)

        self.chk_mcp_enabled = QCheckBox()
        bind_text(self.chk_mcp_enabled, "Enable local Model Context Protocol (MCP) endpoint")
        layout.addWidget(self.chk_mcp_enabled)

        self._lbl_stt_hint = QLabel()
        self._lbl_stt_hint.setWordWrap(True)
        bind_text(
            self._lbl_stt_hint,
            "Tip: Manage custom AI Skills and download offline TinyASR speech-to-text packs anytime in Settings → AI Skills / STT.",
        )
        layout.addWidget(self._lbl_stt_hint)

        layout.addStretch(1)
        return _wrap_scroll(page)

    # ── Step 5: Ready to Start ────────────────────────────────────────────
    def _build_step_ready(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(12)

        self._s5_title = QLabel()
        bind_text(self._s5_title, "You're All Set!")
        layout.addWidget(self._s5_title)

        self._s5_desc = QLabel()
        self._s5_desc.setWordWrap(True)
        bind_text(
            self._s5_desc,
            "Review your initial configuration below. You can reopen this guide anytime from the version badge in the top toolbar or Settings → About.",
        )
        layout.addWidget(self._s5_desc)

        self._summary_card = QFrame()
        self._summary_card.setObjectName("onboardingSummaryCard")
        grid = QGridLayout(self._summary_card)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)
        summary_defs = (
            ("language", "Language:"),
            ("theme", "Theme:"),
            ("working_folder", "Working Folder:"),
            ("peak_profile", "Peak profile:"),
            ("plot_bg", "Plot background:"),
            ("updates", "Updates:"),
            ("ai", "AI & MCP:"),
        )
        for row_idx, (key, label_key) in enumerate(summary_defs):
            lbl_k = QLabel()
            bind_text(lbl_k, label_key)
            lbl_v = QLabel()
            lbl_v.setWordWrap(True)
            lbl_v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(lbl_k, row_idx, 0, Qt.AlignTop)
            grid.addWidget(lbl_v, row_idx, 1)
            self._summary_rows[key] = (lbl_k, lbl_v)
        grid.setColumnStretch(1, 1)
        layout.addWidget(self._summary_card)

        self._s5_quick_title = QLabel()
        bind_text(self._s5_quick_title, "Quick Actions")
        layout.addWidget(self._s5_quick_title)

        qa_row = QHBoxLayout()
        qa_row.setSpacing(10)
        self.btn_quick_open = QPushButton()
        bind_text(self.btn_quick_open, "Open Data Files…")
        self.btn_quick_open.setIcon(Icons.open(size=15))
        self.btn_quick_open.setCursor(Qt.PointingHandCursor)
        self.btn_quick_open.clicked.connect(
            lambda: self.quick_action_requested.emit({"type": "open_files", "target": ""})
        )

        self.btn_quick_manual = QPushButton()
        bind_text(self.btn_quick_manual, "Open User Manual")
        self.btn_quick_manual.setIcon(Icons.manual(size=15))
        self.btn_quick_manual.setCursor(Qt.PointingHandCursor)
        self.btn_quick_manual.clicked.connect(
            lambda: self.quick_action_requested.emit({"type": "docs", "target": "user_manual/"})
        )

        self.btn_quick_settings = QPushButton()
        bind_text(self.btn_quick_settings, "Open Full Settings")
        self.btn_quick_settings.setIcon(Icons.settings(size=15))
        self.btn_quick_settings.setCursor(Qt.PointingHandCursor)
        self.btn_quick_settings.clicked.connect(
            lambda: self.quick_action_requested.emit({"type": "settings", "target": "general"})
        )

        qa_row.addWidget(self.btn_quick_open)
        qa_row.addWidget(self.btn_quick_manual)
        qa_row.addWidget(self.btn_quick_settings)
        qa_row.addStretch(1)
        layout.addLayout(qa_row)

        layout.addStretch(1)
        return _wrap_scroll(page)

    # ── Hydration & Collection ────────────────────────────────────────────
    def apply_initial_data(self, data: dict[str, Any], start_step: int = 0) -> None:
        """Populate onboarding controls from ``VMWelcome.load_initial_data()``."""
        lang_code = normalize_language(data.get("language", get_language()))
        lang_idx = self.cbb_language.findData(lang_code)
        if lang_idx >= 0:
            self.cbb_language.blockSignals(True)
            self.cbb_language.setCurrentIndex(lang_idx)
            self.cbb_language.blockSignals(False)

        self._selected_theme = normalize_theme_key(data.get("theme", "gray"))
        self._update_theme_swatch_selection()

        self.le_working_folder.setText(str(data.get("working_folder", "") or ""))
        self.chk_check_updates.setChecked(bool(data.get("check_updates_startup", True)))
        self.chk_show_whats_new.setChecked(bool(data.get("show_whats_new_on_update", True)))

        profile = str(data.get("peak_profile", "") or "")
        self._selected_peak_profile = (
            profile if profile in BUILTIN_PEAK_PROFILES else "Raman (cm⁻¹)"
        )
        self._update_profile_card_selection()

        self.chk_fit_negative.setChecked(bool(data.get("fit_negative", False)))
        plot_bg = str(data.get("plot_background", "Light Mode") or "Light Mode")
        set_combo_by_data_or_text(self.cbb_plot_bg, plot_bg)

        ai = data.get("ai_settings") or {}
        self.edit_ai_url.setText(str(ai.get("custom_base_url", "") or ""))
        self.edit_ai_models.setText(str(ai.get("custom_models", "") or ""))
        self.edit_ai_label.setText(str(ai.get("custom_label", "") or ""))
        self.edit_ai_key.setText(str(ai.get("api_key_Custom", "") or ""))
        self.chk_mcp_enabled.setChecked(bool(data.get("mcp_enabled", False)))

        self.go_to_step(max(0, min(_STEP_COUNT - 1, int(start_step))))
        self._refresh_summary()

    def collect_choices(self) -> dict[str, Any]:
        """Return all user selections from the onboarding wizard."""
        return {
            "language": self.cbb_language.currentData() or "en",
            "theme": self._selected_theme,
            "working_folder": self.le_working_folder.text().strip(),
            "check_updates_startup": self.chk_check_updates.isChecked(),
            "show_whats_new_on_update": self.chk_show_whats_new.isChecked(),
            "peak_profile": self._selected_peak_profile,
            "fit_negative": self.chk_fit_negative.isChecked(),
            "plot_background": combo_data_or_text(self.cbb_plot_bg) or "Light Mode",
            "ai_provider": combo_data_or_text(self.cbb_ai_provider) or "Custom",
            "ai_api_key": self.edit_ai_key.text().strip(),
            "custom_base_url": self.edit_ai_url.text().strip(),
            "custom_models": self.edit_ai_models.text().strip(),
            "custom_label": self.edit_ai_label.text().strip(),
            "mcp_enabled": self.chk_mcp_enabled.isChecked(),
        }

    def set_working_folder_restored(self, folder: str, had_config: bool) -> None:
        self.le_working_folder.setText(folder)
        self._restored_config_notice = bool(had_config)
        self.lbl_config_restored.setVisible(self._restored_config_notice)
        self._refresh_summary()

    def set_connection_test_result(self, success: bool, message: str) -> None:
        self.btn_test_ai.setEnabled(True)
        tok = current_tokens()
        if success:
            self.lbl_ai_test_status.setText(f"✓ {message}")
            self.lbl_ai_test_status.setStyleSheet(
                f"color: {tok.success}; font-size: 11px; font-weight: 600;"
            )
        else:
            first_line = message.splitlines()[0] if message else tr("Failed")
            self.lbl_ai_test_status.setText(f"✕ {first_line}")
            self.lbl_ai_test_status.setStyleSheet(f"color: {tok.error}; font-size: 11px;")
        self.lbl_ai_test_status.setToolTip(message)

    # ── Navigation ────────────────────────────────────────────────────────
    @property
    def current_step(self) -> int:
        return self._stack.currentIndex()

    def go_to_step(self, index: int) -> None:
        clamped = max(0, min(_STEP_COUNT - 1, int(index)))
        prev = self._stack.currentIndex()
        if prev >= 0 and prev < clamped:
            self._completed_steps.add(prev)
        self._visited_steps.add(clamped)
        self._step_delegate.set_completed_steps(self._completed_steps)

        self._nav_list.blockSignals(True)
        self._nav_list.setCurrentRow(clamped)
        self._nav_list.blockSignals(False)
        self._stack.setCurrentIndex(clamped)
        self._nav_list.viewport().update()

        self._update_navigation_chrome()
        if clamped == _STEP_COUNT - 1:
            self._refresh_summary()
        self.step_changed.emit(clamped)

    def _on_nav_row_changed(self, row: int) -> None:
        if 0 <= row < _STEP_COUNT and row != self._stack.currentIndex():
            self.go_to_step(row)

    def _go_back(self) -> None:
        if self.current_step > 0:
            self.go_to_step(self.current_step - 1)

    def _go_next(self) -> None:
        if self.current_step < _STEP_COUNT - 1:
            self._completed_steps.add(self.current_step)
            self.go_to_step(self.current_step + 1)

    def _on_next_clicked(self) -> None:
        if self.current_step >= _STEP_COUNT - 1:
            self.finish_requested.emit(self.collect_choices())
        else:
            self._go_next()

    def _update_navigation_chrome(self) -> None:
        idx = self.current_step
        self.btn_back.setEnabled(idx > 0)
        self.btn_skip_step.setVisible(idx in _STEP_OPTIONAL_INDICES)
        if idx >= _STEP_COUNT - 1:
            bind_text(self.btn_next, "Start Using SPECTROview")
            self.btn_next.setIcon(Icons.check(size=15))
        else:
            bind_text(self.btn_next, "Next")
            self.btn_next.setIcon(Icons.get("chevron_right", size=15))

        self._progress_bar.setValue(idx + 1)
        self._lbl_progress.setText(
            tr("Step {current} of {total}", current=idx + 1, total=_STEP_COUNT)
        )

    # ── Slots ─────────────────────────────────────────────────────────────
    def _on_language_changed(self, index: int) -> None:
        code = self.cbb_language.itemData(index)
        if code:
            self.language_preview_requested.emit(str(code))

    def _on_theme_swatch_clicked(self, theme_key: str) -> None:
        self._selected_theme = normalize_theme_key(theme_key)
        self._update_theme_swatch_selection()
        self.theme_preview_requested.emit(self._selected_theme)

    def _update_theme_swatch_selection(self) -> None:
        for key, swatch in self._theme_swatches.items():
            swatch.set_active(key == self._selected_theme)

    def _on_peak_profile_selected(self, name: str) -> None:
        self._selected_peak_profile = name
        self._update_profile_card_selection()
        self._refresh_summary()

    def _update_profile_card_selection(self) -> None:
        for key, card in self._profile_cards.items():
            card.set_active(key == self._selected_peak_profile)

    def _on_browse_working_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            tr("Select SPECTROview Working Folder"),
            self.le_working_folder.text().strip(),
        )
        if folder:
            self.working_folder_selected.emit(folder)

    def _on_open_working_folder(self) -> None:
        folder = self.le_working_folder.text().strip()
        if folder:
            if not os.path.exists(folder):
                try:
                    os.makedirs(folder, exist_ok=True)
                except OSError:
                    pass
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _on_ai_provider_changed(self, _index: int) -> None:
        self._apply_ai_provider_visibility()

    def _apply_ai_provider_visibility(self) -> None:
        provider = combo_data_or_text(self.cbb_ai_provider) or "Custom"
        is_custom = provider == "Custom"
        is_ollama = provider == "Ollama"
        self._ai_key_row_widget.setVisible(not is_ollama)
        self._ai_url_row_widget.setVisible(is_custom)
        self._ai_models_row_widget.setVisible(is_custom)
        self._ai_label_row_widget.setVisible(is_custom)

    def _on_test_connection_clicked(self) -> None:
        provider = combo_data_or_text(self.cbb_ai_provider) or "Custom"
        api_key = self.edit_ai_key.text().strip()
        base_url = self.edit_ai_url.text().strip() if provider == "Custom" else ""
        models_text = self.edit_ai_models.text().strip() if provider == "Custom" else ""
        model = models_text.split(",")[0].strip() if models_text else ""

        self.btn_test_ai.setEnabled(False)
        self.lbl_ai_test_status.setText(tr("Testing connection…"))
        self.lbl_ai_test_status.setStyleSheet(
            f"color: {current_tokens().warning}; font-size: 11px;"
        )
        self.test_connection_requested.emit(provider, api_key, base_url, model)

    def _refresh_summary(self) -> None:
        if not self._summary_rows:
            return
        lang_code = self.cbb_language.currentData() or get_language()
        lang_label = dict(SUPPORTED_LANGUAGES).get(str(lang_code), str(lang_code))
        folder = self.le_working_folder.text().strip()
        folder_text = folder if folder else tr("Not configured yet (optional)")
        updates_text = (
            tr("Auto-check enabled")
            if self.chk_check_updates.isChecked()
            else tr("Manual check only")
        )
        provider = combo_data_or_text(self.cbb_ai_provider) or "Custom"
        has_ai = bool(self.edit_ai_key.text().strip() or self.edit_ai_url.text().strip() or provider == "Ollama")
        mcp_text = tr("MCP enabled") if self.chk_mcp_enabled.isChecked() else tr("MCP disabled")
        ai_text = f"{provider} · {mcp_text}" if has_ai else f"{tr('Not configured')} · {mcp_text}"

        values = {
            "language": lang_label,
            "theme": _theme_display_name(self._selected_theme),
            "working_folder": folder_text,
            "peak_profile": self._selected_peak_profile,
            "plot_bg": tr(combo_data_or_text(self.cbb_plot_bg) or "Light Mode"),
            "updates": updates_text,
            "ai": ai_text,
        }
        for key, val in values.items():
            if key in self._summary_rows:
                self._summary_rows[key][1].setText(val)

    # ── Retranslation & Theming ───────────────────────────────────────────
    def _retranslate_dynamic(self) -> None:
        for idx in range(_STEP_COUNT):
            item = self._nav_list.item(idx)
            if item is not None:
                item.setText(_step_title(idx))
        for swatch in self._theme_swatches.values():
            swatch.retranslate()
        for card in self._profile_cards.values():
            card.retranslate()
        self._update_navigation_chrome()
        self._refresh_summary()
        self._nav_list.viewport().update()

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        self._rail.setStyleSheet(
            f"QFrame#onboardingRail {{ background-color: {tok.sidebar_bg}; border: none; }}"
        )
        self._lbl_brand.setStyleSheet(
            f"color: {tok.text_primary}; font-size: 14px; font-weight: 700;"
        )
        self._lbl_brand_ver.setStyleSheet(
            f"color: {tok.text_muted}; font-size: 11px;"
        )
        self._nav_list.setStyleSheet("QListWidget { background: transparent; border: none; }")
        self._lbl_progress.setStyleSheet(f"color: {tok.text_muted}; font-size: 11px;")

        title_css = f"color: {tok.text_primary}; font-size: 20px; font-weight: 700;"
        desc_css = f"color: {tok.text_secondary}; font-size: 12px;"
        subhead_css = f"color: {tok.text_primary}; font-size: 13px; font-weight: 600;"
        for title_lbl in (self._s1_title, self._s2_title, self._s3_title, self._s4_title, self._s5_title):
            title_lbl.setStyleSheet(title_css)
        for desc_lbl in (self._s1_subtitle, self._s2_desc, self._s3_desc, self._s4_desc, self._s5_desc):
            desc_lbl.setStyleSheet(desc_css)
        for sub_lbl in (self._lbl_theme, self._s2_updates_title, self._s5_quick_title):
            sub_lbl.setStyleSheet(subhead_css)

        for card, lbl_icon, lbl_t, lbl_d, icon_key in self._capability_cards:
            card.setStyleSheet(
                f"QFrame#{card.objectName()} {{"
                f" background-color: {tok.surface}; border: 1px solid {tok.border}; border-radius: 9px; }}"
            )
            lbl_icon.setPixmap(Icons.pixmap(icon_key, size=22, color=tok.accent))
            lbl_icon.setStyleSheet("border: none;")
            lbl_t.setStyleSheet(f"color: {tok.text_primary}; font-size: 13px; font-weight: 700; border: none;")
            lbl_d.setStyleSheet(f"color: {tok.text_secondary}; font-size: 11px; border: none;")

        for swatch in self._theme_swatches.values():
            swatch.refresh_theme_styles()
        for card in self._profile_cards.values():
            card.refresh_theme_styles()

        self.lbl_config_restored.setStyleSheet(
            f"QLabel {{ color: {tok.success}; background-color: {tok.success_tint};"
            f" border: 1px solid {tok.success}; border-radius: 7px;"
            " padding: 7px 12px; font-size: 11px; font-weight: 600; }"
        )
        self._subfolders_card.setStyleSheet(
            f"QFrame#subfoldersCard {{"
            f" background-color: {tok.surface}; border: 1px solid {tok.border}; border-radius: 8px; }}"
        )
        for lbl_name, lbl_desc, _sub, _desc in self._subfolder_labels:
            lbl_name.setStyleSheet(f"color: {tok.accent}; font-size: 11px; font-weight: 700; border: none;")
            lbl_desc.setStyleSheet(f"color: {tok.text_secondary}; font-size: 11px; border: none;")

        for badge in self._ai_badges:
            badge.setStyleSheet(
                f"QLabel {{ color: {tok.accent}; background-color: {tok.accent_tint};"
                f" border: 1px solid {tok.accent}; border-radius: 9px;"
                " padding: 3px 10px; font-size: 10px; font-weight: 700; }"
            )
        self._lbl_vault_note.setStyleSheet(
            f"color: {tok.text_muted}; font-size: 11px; font-style: italic;"
        )
        self._lbl_stt_hint.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 11px;"
        )
        self._summary_card.setStyleSheet(
            f"QFrame#onboardingSummaryCard {{"
            f" background-color: {tok.surface}; border: 1px solid {tok.border}; border-radius: 10px; }}"
        )
        for lbl_k, lbl_v in self._summary_rows.values():
            lbl_k.setStyleSheet(f"color: {tok.text_muted}; font-size: 12px; font-weight: 600; border: none;")
            lbl_v.setStyleSheet(f"color: {tok.text_primary}; font-size: 12px; border: none;")

        self._nav_list.viewport().update()
