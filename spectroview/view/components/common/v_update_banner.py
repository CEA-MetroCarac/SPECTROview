"""The in-app notification banner for a newer SPECTROview release."""

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget
from spectroview.i18n import bind_text, bind_tooltip
from spectroview.view.theme import Icons


_DARK_STYLE = """
    QWidget#UpdateBanner {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #1a3a5c, stop:0.5 #1e4976, stop:1 #1a3a5c);
        border-bottom: 1px solid #2d6aad;
    }
    QLabel#banner_icon { color: #64b5f6; font-size: 15px; }
    QLabel#banner_text { color: #e3f2fd; font-size: 12px; }
    QLabel#banner_version { color: #64b5f6; font-weight: bold; font-size: 12px; }
    QPushButton#btn_update {
        background: #2e7d32; color: white; border: 1px solid #66bb6a;
        border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_update:hover { background: #388e3c; }
    QPushButton#btn_download {
        background: #1565c0; color: #e3f2fd; border: 1px solid #42a5f5;
        border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_download:hover { background: #1976d2; }
    QPushButton#btn_skip, QPushButton#btn_dismiss {
        background: transparent; color: #90a4ae; border: 1px solid #546e7a;
        border-radius: 4px; padding: 3px 8px; font-size: 11px;
    }
    QPushButton#btn_skip:hover, QPushButton#btn_dismiss:hover {
        color: #cfd8dc; border-color: #78909c;
    }
"""

_LIGHT_STYLE = """
    QWidget#UpdateBanner {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #dbeeff, stop:0.5 #c8e3fb, stop:1 #dbeeff);
        border-bottom: 1px solid #90caf9;
    }
    QLabel#banner_icon { color: #1565c0; font-size: 15px; }
    QLabel#banner_text { color: #1a2e46; font-size: 12px; }
    QLabel#banner_version { color: #1565c0; font-weight: bold; font-size: 12px; }
    QPushButton#btn_update {
        background: #2e7d32; color: white; border: none; border-radius: 4px;
        padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_update:hover { background: #388e3c; }
    QPushButton#btn_download {
        background: #1976d2; color: white; border: none; border-radius: 4px;
        padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_download:hover { background: #1565c0; }
    QPushButton#btn_skip, QPushButton#btn_dismiss {
        background: transparent; color: #546e7a; border: 1px solid #b0bec5;
        border-radius: 4px; padding: 3px 8px; font-size: 11px;
    }
    QPushButton#btn_skip:hover, QPushButton#btn_dismiss:hover {
        color: #37474f; border-color: #78909c;
    }
"""

_MODERN_GRAY_STYLE = """
    QWidget#UpdateBanner {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #3E4A59, stop:0.5 #465568, stop:1 #3E4A59);
        border-bottom: 1px solid #5B7EB3;
    }
    QLabel#banner_icon { color: #7DB4FA; font-size: 15px; }
    QLabel#banner_text { color: #ECECEE; font-size: 12px; }
    QLabel#banner_version { color: #7DB4FA; font-weight: bold; font-size: 12px; }
    QPushButton#btn_update {
        background: #2E7D32; color: white; border: 1px solid #4AD994;
        border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_update:hover { background: #388E3C; }
    QPushButton#btn_download {
        background: #3E7CE0; color: #FFFFFF; border: 1px solid #5290F2;
        border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_download:hover { background: #5290F2; }
    QPushButton#btn_skip, QPushButton#btn_dismiss {
        background: transparent; color: #C6C6C6; border: 1px solid #6A6A6A;
        border-radius: 4px; padding: 3px 8px; font-size: 11px;
    }
    QPushButton#btn_skip:hover, QPushButton#btn_dismiss:hover {
        color: #ECECEE; border-color: #888888;
    }
"""

_MODERN_WARM_STYLE = """
    QWidget#UpdateBanner {
        background: #E8E3DB;
        border-bottom: 1px solid #D5CFC3;
    }
    QLabel#banner_icon { color: #18181A; font-size: 15px; }
    QLabel#banner_text { color: #1C1C1E; font-size: 12px; }
    QLabel#banner_version { color: #18181A; font-weight: bold; font-size: 12px; }
    QPushButton#btn_update {
        background: #18181A; color: white; border: none; border-radius: 4px;
        padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_update:hover { background: #2C2C2E; }
    QPushButton#btn_download {
        background: #FAF7F2; color: #1C1C1E; border: 1px solid #D5CFC3;
        border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold;
    }
    QPushButton#btn_download:hover { background: #FFFFFF; }
    QPushButton#btn_skip, QPushButton#btn_dismiss {
        background: transparent; color: #6E6A63; border: 1px solid #D5CFC3;
        border-radius: 4px; padding: 3px 8px; font-size: 11px;
    }
    QPushButton#btn_skip:hover, QPushButton#btn_dismiss:hover {
        color: #1C1C1E; border-color: #18181A;
    }
"""


class VUpdateBanner(QWidget):
    """Display release actions and start the supplied automatic-update callback."""

    def __init__(
        self,
        tag: str,
        html_url: str,
        on_skip,
        on_dismiss,
        on_update=None,
        wheel_url: str = "",
        wheel_sha256: str = "",
        parent=None,
        *,
        action_label: str = "Update",
        action_tooltip: str = "",
        current_version: str = "",
    ):
        super().__init__(parent)
        self._tag = tag
        self._html_url = html_url
        self._on_skip = on_skip
        self._on_dismiss = on_dismiss
        self._on_update = on_update
        self._wheel_url = wheel_url
        self._wheel_sha256 = wheel_sha256
        self._action_label = action_label or "Update"
        self._action_tooltip = action_tooltip
        self._current_version = current_version

        self.setObjectName("UpdateBanner")
        self.setFixedHeight(36)
        self._build_ui()
        self.apply_theme("gray")

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 6, 0)
        layout.setSpacing(8)

        self._icon_label = QLabel()
        self._icon_label.setObjectName("banner_icon")
        self._icon_label.setPixmap(Icons.pixmap("check_update", size=18, color="#64B5F6"))
        layout.addWidget(self._icon_label)

        text_label = QLabel()
        bind_text(text_label, "A new version of SPECTROview is available:")
        text_label.setObjectName("banner_text")
        layout.addWidget(text_label)

        latest_clean = self._tag.lstrip("v")
        version_text = (
            f"{self._current_version.lstrip('v')} → {latest_clean}"
            if self._current_version
            else latest_clean
        )
        version_label = QLabel(version_text)
        version_label.setObjectName("banner_version")
        layout.addWidget(version_label)
        layout.addStretch(1)

        self.btn_update = QPushButton()
        bind_text(self.btn_update, self._action_label)
        self.btn_update.setObjectName("btn_update")
        self.btn_update.setIcon(Icons.download(color="#FFFFFF"))
        self.btn_update.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_update.clicked.connect(self._request_update)
        self.btn_update.setEnabled(bool(self._wheel_url and self._on_update))
        if not self.btn_update.isEnabled():
            if self._action_tooltip:
                self.btn_update.setToolTip(self._action_tooltip)
            else:
                bind_tooltip(self.btn_update, "No automatic update asset is attached to this release.")
        else:
            if self._action_tooltip:
                self.btn_update.setToolTip(self._action_tooltip)
            else:
                bind_tooltip(self.btn_update, "Download, install, and apply this release.")
        layout.addWidget(self.btn_update)

        self.btn_download = QPushButton()
        bind_text(self.btn_download, "Show changelog")
        self.btn_download.setObjectName("btn_download")
        self.btn_download.setIcon(Icons.search(color="#E3F2FD"))
        self.btn_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_download.clicked.connect(self._open_release_page)
        layout.addWidget(self.btn_download)

        self.btn_dismiss = QPushButton()
        bind_text(self.btn_dismiss, "Update later")
        self.btn_dismiss.setObjectName("btn_dismiss")
        self.btn_dismiss.setIcon(Icons.history(color="#90A4AE"))
        self.btn_dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dismiss.clicked.connect(self._dismiss)
        layout.addWidget(self.btn_dismiss)

        self.btn_skip = QPushButton()
        bind_text(self.btn_skip, "Skip this version")
        self.btn_skip.setObjectName("btn_skip")
        self.btn_skip.setIcon(Icons.close(color="#90A4AE"))
        self.btn_skip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_skip.clicked.connect(self._skip)
        layout.addWidget(self.btn_skip)

    def apply_theme(self, theme_key: str) -> None:
        """Switch banner colours to match the application theme."""
        low = str(theme_key or "").strip().lower()
        if low in ("modern_warm", "warm"):
            style = _MODERN_WARM_STYLE
            icon_color = "#18181A"
        elif low in ("gray", "modern_gray", "grey", "modern_grey"):
            style = _MODERN_GRAY_STYLE
            icon_color = "#7DB4FA"
        elif low in ("dark", "classic_dark"):
            style = _DARK_STYLE
            icon_color = "#64B5F6"
        else:
            style = _LIGHT_STYLE
            icon_color = "#1565C0"
        self.setStyleSheet(style)
        if hasattr(self, "_icon_label"):
            self._icon_label.setPixmap(Icons.pixmap("check_update", size=18, color=icon_color))

    def set_download_progress(self, percent: int) -> None:
        """Show automatic-update download progress and prevent duplicate requests."""
        self.btn_update.setEnabled(False)
        self.btn_update.setIcon(Icons.download(color="#FFFFFF"))
        if percent < 0:
            bind_text(self.btn_update, "Downloading…")
        else:
            bind_text(self.btn_update, "Downloading… {percent}%", percent=percent)

    def set_update_error(self) -> None:
        """Restore the update control after a recoverable download failure."""
        self.btn_update.setIcon(Icons.refresh(color="#FFFFFF"))
        bind_text(self.btn_update, "Retry update")
        self.btn_update.setEnabled(bool(self._wheel_url and self._on_update))

    def _request_update(self) -> None:
        if self._on_update is not None and self._wheel_url:
            self._on_update(self._tag, self._wheel_url, self._wheel_sha256)

    def _open_release_page(self) -> None:
        if self._html_url:
            QDesktopServices.openUrl(QUrl(self._html_url))

    def _skip(self) -> None:
        self._on_skip(self._tag)
        self._dismiss()

    def _dismiss(self) -> None:
        self._on_dismiss()
        self.hide()
