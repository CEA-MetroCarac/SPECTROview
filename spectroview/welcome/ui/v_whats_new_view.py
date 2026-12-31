# spectroview/welcome/ui/v_whats_new_view.py
"""Version-aware What's New showcase view with preview thumbnails and lightbox."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from spectroview import ICON_DIR, VERSION
from spectroview.i18n import bind_text, bind_tooltip, get_language, on_language_changed, tr
from spectroview.view.theme import Icons, current_tokens
from spectroview.welcome.m_whats_new import HighlightItem, ReleaseNotes, WhatsNewRepository

_DEFAULT_CHANGELOG_URL = "https://github.com/CEA-MetroCarac/SPECTROview/releases"

_CATEGORY_COLORS: dict[str, str] = {
    "new": "accent",
    "mva": "success",
    "improved": "accent",
    "ui": "warning",
    "ai": "accent",
    "performance": "success",
}


def _category_label(category: str) -> str:
    low = str(category or "new").strip().lower()
    if low == "mva":
        return tr("MVA")
    if low == "ai":
        return tr("AI")
    if low in ("ui", "ux", "ui/ux"):
        return tr("UI / UX")
    if low == "improved":
        return tr("IMPROVED")
    if low == "performance":
        return tr("PERFORMANCE")
    return tr("NEW")


class _ImagePreviewDialog(QDialog):
    """Lightweight themed lightbox displaying a full-resolution release screenshot."""

    def __init__(self, image_path: Path, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title or tr("Preview"))
        self.setModal(True)

        tok = current_tokens()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        pixmap = QPixmap(str(image_path))
        screen = self.screen() or QApplication.primaryScreen()
        max_w, max_h = 1040, 680
        if screen is not None:
            avail = screen.availableGeometry()
            max_w = max(480, min(max_w, avail.width() - 120))
            max_h = max(320, min(max_h, avail.height() - 160))

        self._img_label = QLabel()
        self._img_label.setAlignment(Qt.AlignCenter)
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                max_w,
                max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._img_label.setPixmap(scaled)
        self._img_label.setStyleSheet(
            f"background: {tok.surface_sunken}; border: 1px solid {tok.border}; border-radius: 8px; padding: 6px;"
        )
        layout.addWidget(self._img_label, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        btn_close = QPushButton()
        bind_text(btn_close, "Close")
        btn_close.setProperty("variant", "primary")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setMinimumWidth(90)
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        layout.addLayout(footer)

        self.adjustSize()


class _ClickablePreviewFrame(QFrame):
    """Thumbnail frame supporting click-to-enlarge when backed by a PNG file."""

    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._clickable = False

    def set_clickable(self, enabled: bool) -> None:
        self._clickable = bool(enabled)
        self.setCursor(Qt.PointingHandCursor if enabled else Qt.ArrowCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._clickable and event.button() == Qt.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _HighlightCard(QFrame):
    """One spotlight feature card in the What's New scroll view."""

    action_requested = Signal(dict)

    def __init__(
        self,
        item: HighlightItem,
        repository: WhatsNewRepository,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.item = item
        self._repository = repository
        self._image_path: Optional[Path] = repository.resolve_image(item.image)
        self._pixmap = QPixmap(str(self._image_path)) if self._image_path else QPixmap()
        if self._pixmap.isNull():
            self._image_path = None
        self.setObjectName(f"whatsNewCard_{item.id}")
        self._build_ui()
        self.retranslate()
        self.refresh_theme_styles()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(16)

        text_col = QVBoxLayout()
        text_col.setSpacing(6)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(8)
        self._lbl_badge = QLabel()
        self._lbl_badge.setAlignment(Qt.AlignCenter)
        badge_row.addWidget(self._lbl_badge)
        badge_row.addStretch(1)
        text_col.addLayout(badge_row)

        self._lbl_title = QLabel()
        self._lbl_title.setWordWrap(True)
        self._lbl_title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        text_col.addWidget(self._lbl_title)

        self._lbl_summary = QLabel()
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        text_col.addWidget(self._lbl_summary)

        self._lbl_benefits = QLabel()
        self._lbl_benefits.setWordWrap(True)
        self._lbl_benefits.setTextInteractionFlags(Qt.TextSelectableByMouse)
        text_col.addWidget(self._lbl_benefits)

        text_col.addStretch(1)

        self._btn_action: Optional[QPushButton] = None
        if self.item.action is not None:
            action_row = QHBoxLayout()
            self._btn_action = QPushButton()
            self._btn_action.setCursor(Qt.PointingHandCursor)
            self._btn_action.setIcon(Icons.get("external_link", size=14))
            self._btn_action.setProperty("variant", "pill")
            self._btn_action.setMinimumHeight(28)
            self._btn_action.setStyleSheet("padding: 3px 12px;")
            self._btn_action.clicked.connect(self._on_action_clicked)
            action_row.addWidget(self._btn_action)
            action_row.addStretch(1)
            text_col.addLayout(action_row)

        root.addLayout(text_col, 1)

        # Right-side visual preview (PNG thumbnail with click-to-zoom, or SVG tile fallback)
        self._preview_frame = _ClickablePreviewFrame(self)
        self._preview_frame.setFixedSize(244, 148)
        self._preview_frame.clicked.connect(self._open_lightbox)
        preview_layout = QVBoxLayout(self._preview_frame)
        preview_layout.setContentsMargins(4, 4, 4, 4)
        preview_layout.setSpacing(2)

        self._lbl_preview = QLabel()
        self._lbl_preview.setAlignment(Qt.AlignCenter)
        self._lbl_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        preview_layout.addWidget(self._lbl_preview, 1)

        self._lbl_zoom_hint = QLabel()
        self._lbl_zoom_hint.setAlignment(Qt.AlignCenter)
        self._lbl_zoom_hint.setVisible(self._image_path is not None)
        preview_layout.addWidget(self._lbl_zoom_hint)

        self._preview_frame.set_clickable(self._image_path is not None)
        if self._image_path is not None:
            bind_tooltip(self._preview_frame, "Click to enlarge preview")

        root.addWidget(self._preview_frame, 0, Qt.AlignVCenter)

    def _on_action_clicked(self) -> None:
        if self.item.action is not None:
            self.action_requested.emit(self.item.action.to_payload(get_language()))

    def _open_lightbox(self) -> None:
        if self._image_path is None:
            return
        dlg = _ImagePreviewDialog(
            self._image_path,
            self.item.localized_title(get_language()),
            parent=self,
        )
        dlg.exec()
        dlg.deleteLater()

    def _render_preview(self) -> None:
        tok = current_tokens()
        if self._image_path is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                232,
                122,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._lbl_preview.setPixmap(scaled)
        else:
            icon_key = self.item.icon or "sparkles"
            self._lbl_preview.setPixmap(Icons.pixmap(icon_key, size=48, color=tok.accent))

    def retranslate(self) -> None:
        lang = get_language()
        self._lbl_badge.setText(_category_label(self.item.category))
        self._lbl_title.setText(self.item.localized_title(lang))
        summary = self.item.localized_summary(lang)
        self._lbl_summary.setText(summary)
        self._lbl_summary.setVisible(bool(summary))

        benefits = self.item.localized_benefits(lang)
        if benefits:
            self._lbl_benefits.setText("\n".join(f"• {b}" for b in benefits))
            self._lbl_benefits.setVisible(True)
        else:
            self._lbl_benefits.clear()
            self._lbl_benefits.setVisible(False)

        if self._btn_action is not None and self.item.action is not None:
            raw_label = self.item.action.localized_label(lang) or tr("Learn more")
            self._btn_action.setText(raw_label.replace("&", "&&"))
        if self._image_path is not None:
            self._lbl_zoom_hint.setText(tr("Click to enlarge"))

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f" background-color: {tok.surface};"
            f" border: 1px solid {tok.border};"
            f" border-radius: 10px; }}"
        )
        role = _CATEGORY_COLORS.get(self.item.category.lower(), "accent")
        if role == "success":
            fg, bg = tok.success, tok.success_tint
        elif role == "warning":
            fg, bg = tok.warning, tok.warning_tint
        else:
            fg, bg = tok.accent, tok.accent_tint

        self._lbl_badge.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {fg};"
            " border-radius: 9px; padding: 2px 9px; font-size: 10px; font-weight: 700; }"
        )
        self._lbl_title.setStyleSheet(
            f"color: {tok.text_primary}; font-size: 14px; font-weight: 700; border: none;"
        )
        self._lbl_summary.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 12px; border: none;"
        )
        self._lbl_benefits.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 11px; border: none;"
        )
        if self._image_path is not None:
            self._preview_frame.setStyleSheet(
                f"background-color: {tok.surface_sunken}; border: 1px solid {tok.border_subtle}; border-radius: 8px;"
            )
            self._lbl_zoom_hint.setStyleSheet(
                f"color: {tok.text_muted}; font-size: 10px; border: none;"
            )
        else:
            self._preview_frame.setStyleSheet(
                f"background-color: {tok.accent_tint}; border: 1px solid {tok.border_subtle}; border-radius: 8px;"
            )
        self._lbl_preview.setStyleSheet("border: none; background: transparent;")
        self._render_preview()


class VWhatsNewView(QWidget):
    """Focused release-highlights showcase view for newly upgraded versions."""

    continue_requested = Signal()
    switch_to_onboarding_requested = Signal()
    action_requested = Signal(dict)

    def __init__(
        self,
        repository: WhatsNewRepository,
        release: Optional[ReleaseNotes] = None,
        current_version: str = VERSION,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._repository = repository
        self._current_version = str(current_version or VERSION).strip().lstrip("vV")
        self._releases = repository.list_releases()
        self._release: Optional[ReleaseNotes] = (
            release
            if release is not None
            else (
                repository.resolve_release_for_version(self._current_version)
                or (self._releases[0] if self._releases else None)
            )
        )
        self._cards: list[_HighlightCard] = []

        self._build_ui()
        self._populate_release()
        self.refresh_theme_styles()
        on_language_changed(self, self._retranslate_dynamic, slot_key="whats_new_dynamic")

    @property
    def current_release(self) -> Optional[ReleaseNotes]:
        return self._release

    def set_release(self, release: Optional[ReleaseNotes]) -> None:
        """Display *release* in the showcase view."""
        self._release = release
        if release is not None and hasattr(self, "cbb_release"):
            idx = self.cbb_release.findData(release.version)
            if idx >= 0:
                self.cbb_release.blockSignals(True)
                self.cbb_release.setCurrentIndex(idx)
                self.cbb_release.blockSignals(False)
        self._populate_release()

    def set_chain_to_onboarding(self, enabled: bool) -> None:
        """Configure footer actions when What's New chains directly into Onboarding."""
        if enabled:
            bind_text(self.btn_continue, "Continue to Setup Guide")
            self.btn_continue.setIcon(Icons.get("chevron_right", size=15))
            self.btn_setup_guide.setVisible(False)
        else:
            bind_text(self.btn_continue, "Continue")
            self.btn_continue.setIcon(Icons.check(size=15))
            self.btn_setup_guide.setVisible(True)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Hero Header ───────────────────────────────────────────────────
        self._header = QFrame(self)
        self._header.setObjectName("whatsNewHeader")
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(24, 18, 24, 16)
        header_layout.setSpacing(14)

        self._lbl_logo = QLabel()
        logo_path = os.path.join(ICON_DIR, "logo_spectroview.png")
        if os.path.isfile(logo_path):
            self._lbl_logo.setPixmap(
                QPixmap(logo_path).scaled(46, 46, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        header_layout.addWidget(self._lbl_logo, 0, Qt.AlignVCenter)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)

        pill_row = QHBoxLayout()
        pill_row.setSpacing(8)
        self._lbl_eyebrow = QLabel()
        pill_row.addWidget(self._lbl_eyebrow)
        self._lbl_version_pill = QLabel()
        pill_row.addWidget(self._lbl_version_pill)
        pill_row.addStretch(1)

        # Version switcher (visible only when manifest lists multiple releases)
        self.cbb_release = QComboBox()
        for rel in self._releases:
            self.cbb_release.addItem(f"v{rel.version}", rel.version)
        self.cbb_release.setVisible(len(self._releases) > 1)
        self.cbb_release.currentIndexChanged.connect(self._on_release_selected)
        pill_row.addWidget(self.cbb_release)
        title_col.addLayout(pill_row)

        self._lbl_headline = QLabel()
        self._lbl_headline.setWordWrap(True)
        self._lbl_headline.setTextInteractionFlags(Qt.TextSelectableByMouse)
        title_col.addWidget(self._lbl_headline)

        self._lbl_summary = QLabel()
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        title_col.addWidget(self._lbl_summary)

        header_layout.addLayout(title_col, 1)
        root.addWidget(self._header)

        self._header_divider = QFrame()
        self._header_divider.setFrameShape(QFrame.HLine)
        root.addWidget(self._header_divider)

        # ── Scrollable Highlights Body ────────────────────────────────────
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(24, 16, 24, 16)
        self._body_layout.setSpacing(12)

        self._cards_container = QWidget()
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(12)
        self._body_layout.addWidget(self._cards_container)

        self._grp_improvements = QFrame()
        self._grp_improvements.setObjectName("whatsNewImprovements")
        imp_layout = QVBoxLayout(self._grp_improvements)
        imp_layout.setContentsMargins(16, 12, 16, 12)
        imp_layout.setSpacing(6)

        self._lbl_imp_title = QLabel()
        bind_text(self._lbl_imp_title, "Also Improved in This Release")
        imp_layout.addWidget(self._lbl_imp_title)

        self._lbl_imp_list = QLabel()
        self._lbl_imp_list.setWordWrap(True)
        self._lbl_imp_list.setTextInteractionFlags(Qt.TextSelectableByMouse)
        imp_layout.addWidget(self._lbl_imp_list)
        self._body_layout.addWidget(self._grp_improvements)

        self._lbl_empty = QLabel()
        self._lbl_empty.setWordWrap(True)
        self._lbl_empty.setAlignment(Qt.AlignCenter)
        bind_text(
            self._lbl_empty,
            "No release highlights are bundled for this version yet. Check the full changelog on GitHub for details.",
        )
        self._body_layout.addWidget(self._lbl_empty)
        self._body_layout.addStretch(1)

        self._scroll.setWidget(self._body)
        root.addWidget(self._scroll, 1)

        # ── Footer ────────────────────────────────────────────────────────
        self._footer_divider = QFrame()
        self._footer_divider.setFrameShape(QFrame.HLine)
        root.addWidget(self._footer_divider)

        footer = QWidget(self)
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(20, 12, 20, 12)
        footer_layout.setSpacing(10)

        self.btn_changelog = QPushButton()
        bind_text(self.btn_changelog, "View Full Changelog")
        self.btn_changelog.setIcon(Icons.github(size=15))
        self.btn_changelog.setProperty("variant", "ghost")
        self.btn_changelog.setCursor(Qt.PointingHandCursor)
        self.btn_changelog.clicked.connect(self._open_changelog)
        footer_layout.addWidget(self.btn_changelog)

        self.btn_setup_guide = QPushButton()
        bind_text(self.btn_setup_guide, "Open Setup Guide")
        self.btn_setup_guide.setIcon(Icons.settings(size=15))
        self.btn_setup_guide.setProperty("variant", "ghost")
        self.btn_setup_guide.setCursor(Qt.PointingHandCursor)
        self.btn_setup_guide.clicked.connect(self.switch_to_onboarding_requested.emit)
        footer_layout.addWidget(self.btn_setup_guide)

        footer_layout.addStretch(1)

        self.btn_continue = QPushButton()
        bind_text(self.btn_continue, "Continue")
        self.btn_continue.setIcon(Icons.check(size=15))
        self.btn_continue.setProperty("variant", "primary")
        self.btn_continue.setCursor(Qt.PointingHandCursor)
        self.btn_continue.setMinimumWidth(130)
        self.btn_continue.setMinimumHeight(34)
        self.btn_continue.clicked.connect(self.continue_requested.emit)
        footer_layout.addWidget(self.btn_continue)

        root.addWidget(footer)

    def _clear_cards(self) -> None:
        self._cards.clear()
        while self._cards_layout.count():
            item = self._cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _populate_release(self) -> None:
        self._clear_cards()
        rel = self._release
        lang = get_language()

        if rel is None:
            self._lbl_eyebrow.setText(tr("What's New"))
            self._lbl_version_pill.setText(f"v{self._current_version}")
            self._lbl_headline.setText(tr("SPECTROview v{version}", version=self._current_version))
            self._lbl_summary.setVisible(False)
            self._grp_improvements.setVisible(False)
            self._lbl_empty.setVisible(True)
            return

        self._lbl_empty.setVisible(False)
        if hasattr(self, "cbb_release"):
            idx = self.cbb_release.findData(rel.version)
            if idx >= 0:
                self.cbb_release.blockSignals(True)
                self.cbb_release.setCurrentIndex(idx)
                self.cbb_release.blockSignals(False)

        self._lbl_eyebrow.setText(tr("What's New in SPECTROview"))
        self._lbl_version_pill.setText(f"v{rel.version}")
        self._lbl_headline.setText(rel.localized_headline(lang))
        summary = rel.localized_summary(lang)
        self._lbl_summary.setText(summary)
        self._lbl_summary.setVisible(bool(summary))

        for highlight in rel.highlights:
            card = _HighlightCard(highlight, self._repository, self._cards_container)
            card.action_requested.connect(self.action_requested.emit)
            self._cards_layout.addWidget(card)
            self._cards.append(card)

        improvements = rel.localized_improvements(lang)
        if improvements:
            self._lbl_imp_list.setText("\n".join(f"• {line}" for line in improvements))
            self._grp_improvements.setVisible(True)
        else:
            self._lbl_imp_list.clear()
            self._grp_improvements.setVisible(False)

    def _on_release_selected(self, index: int) -> None:
        ver = self.cbb_release.itemData(index)
        if ver:
            rel = self._repository.get_release(str(ver))
            if rel is not None:
                self._release = rel
                self._populate_release()

    def _open_changelog(self) -> None:
        url = (
            self._release.changelog_url
            if self._release is not None and self._release.changelog_url
            else _DEFAULT_CHANGELOG_URL
        )
        QDesktopServices.openUrl(QUrl(url))

    def _retranslate_dynamic(self) -> None:
        rel = self._release
        lang = get_language()
        if rel is None:
            self._lbl_eyebrow.setText(tr("What's New"))
            self._lbl_headline.setText(tr("SPECTROview v{version}", version=self._current_version))
        else:
            self._lbl_eyebrow.setText(tr("What's New in SPECTROview"))
            self._lbl_headline.setText(rel.localized_headline(lang))
            self._lbl_summary.setText(rel.localized_summary(lang))
            improvements = rel.localized_improvements(lang)
            if improvements:
                self._lbl_imp_list.setText("\n".join(f"• {line}" for line in improvements))
        for card in self._cards:
            card.retranslate()

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        self._header.setStyleSheet(
            f"QFrame#whatsNewHeader {{ background-color: {tok.sidebar_bg}; border: none; }}"
        )
        self._lbl_eyebrow.setStyleSheet(
            f"color: {tok.accent}; font-size: 11px; font-weight: 700; text-transform: uppercase;"
        )
        self._lbl_version_pill.setStyleSheet(
            f"QLabel {{ color: {tok.accent}; background-color: {tok.accent_tint};"
            f" border: 1px solid {tok.accent}; border-radius: 9px;"
            " padding: 2px 9px; font-size: 11px; font-weight: 700; }"
        )
        self._lbl_headline.setStyleSheet(
            f"color: {tok.text_primary}; font-size: 19px; font-weight: 700;"
        )
        self._lbl_summary.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 12px;"
        )
        self._grp_improvements.setStyleSheet(
            f"QFrame#whatsNewImprovements {{"
            f" background-color: {tok.surface};"
            f" border: 1px solid {tok.border};"
            f" border-radius: 10px; }}"
        )
        self._lbl_imp_title.setStyleSheet(
            f"color: {tok.text_primary}; font-size: 13px; font-weight: 700; border: none;"
        )
        self._lbl_imp_list.setStyleSheet(
            f"color: {tok.text_secondary}; font-size: 12px; border: none;"
        )
        self._lbl_empty.setStyleSheet(
            f"color: {tok.text_muted}; font-size: 13px; padding: 28px;"
        )
        for card in self._cards:
            card.refresh_theme_styles()
