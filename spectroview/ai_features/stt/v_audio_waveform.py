# spectroview/ai_features/stt/v_audio_waveform.py
"""Lightweight theme-aware live audio waveform bar visualizer (pure QPainter)."""

from __future__ import annotations

from collections import deque
import math
from typing import Optional

from PySide6.QtCore import QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from spectroview.view.theme import current_tokens


class VAudioWaveformWidget(QWidget):
    """Mirrored vertical bar waveform updated at ~30 FPS only while active."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        bar_count: int = 32,
        fps_interval_ms: int = 33,
    ) -> None:
        super().__init__(parent)
        self._bar_count = max(12, int(bar_count))
        self._bars: deque[float] = deque([0.0] * self._bar_count, maxlen=self._bar_count)
        self._target_level = 0.0
        self._smoothed_level = 0.0
        self._speech_active = False
        self._mode = "idle"  # "idle" | "listening" | "processing" | "stopping"
        self._phase = 0.0

        self.setObjectName("sttWaveformWidget")
        self.setFixedHeight(24)
        self.setMinimumWidth(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._timer = QTimer(self)
        self._timer.setInterval(max(16, int(fps_interval_ms)))
        self._timer.timeout.connect(self._on_tick)

        self._accent_color = QColor("#3B82F6")
        self._muted_color = QColor("#8A8F98")
        self._processing_color = QColor("#FFA726")
        self.refresh_theme_styles()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_animating(self) -> bool:
        return self._timer.isActive()

    def refresh_theme_styles(self) -> None:
        """Refresh palette colors from active SPECTROview theme tokens."""
        tok = current_tokens()
        self._accent_color = QColor(tok.accent)
        self._muted_color = QColor(tok.text_muted)
        self._processing_color = QColor(getattr(tok, "warning", "#FFA726") or "#FFA726")
        self.update()

    def start(self) -> None:
        """Begin animating waveform updates."""
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        """Stop timer and reset bars to a flat baseline (zero idle CPU)."""
        self._timer.stop()
        self._target_level = 0.0
        self._smoothed_level = 0.0
        self._speech_active = False
        self._bars = deque([0.0] * self._bar_count, maxlen=self._bar_count)
        self.update()

    def set_mode(self, mode: str) -> None:
        """Update visualizer state: ``idle``, ``listening``, ``processing``, or ``stopping``."""
        self._mode = mode
        if mode == "idle":
            self.stop()
        else:
            if mode == "stopping":
                self._target_level = 0.0
                self._speech_active = False
            self.start()
            self.update()

    def push_level(self, level: float, speech_active: bool = False) -> None:
        """Supply latest normalized audio amplitude in ``[0.0, 1.0]``."""
        clamped = max(0.0, min(1.0, float(level)))
        self._target_level = clamped
        self._speech_active = bool(speech_active)

    def _on_tick(self) -> None:
        # Fast attack for snappy speech response, smooth decay during pauses.
        if self._target_level > self._smoothed_level:
            self._smoothed_level += (self._target_level - self._smoothed_level) * 0.65
        else:
            self._smoothed_level += (self._target_level - self._smoothed_level) * 0.22

        # Slight target decay prevents stale peaks if audio callbacks pause briefly.
        self._target_level *= 0.85
        self._phase += 0.35

        bar_val = self._smoothed_level
        if self._mode == "stopping":
            bar_val *= 0.45
        elif self._speech_active and bar_val > 0.04:
            # Subtle organic modulation so sustained vowels look natural.
            mod = 0.88 + 0.12 * math.sin(self._phase)
            bar_val = min(1.0, bar_val * mod)

        self._bars.append(bar_val)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            w = float(self.width())
            h = float(self.height())
            if w <= 2.0 or h <= 2.0:
                return

            n = len(self._bars)
            gap = 2.0
            total_gap = gap * (n - 1)
            bar_w = max(1.5, min(4.0, (w - total_gap) / max(1, n)))
            content_w = n * bar_w + total_gap
            start_x = max(0.0, (w - content_w) * 0.5)
            center_y = h * 0.5
            max_bar_h = max(4.0, h - 4.0)
            min_bar_h = 2.5

            if self._mode == "processing":
                active_col = self._processing_color
            else:
                active_col = self._accent_color
            idle_col = QColor(self._muted_color)
            idle_col.setAlpha(135)

            painter.setPen(Qt.NoPen)
            for idx, val in enumerate(self._bars):
                # Emphasize newer bars on the right with subtle envelope opacity.
                bar_h = min_bar_h + (max_bar_h - min_bar_h) * val
                x = start_x + idx * (bar_w + gap)
                y = center_y - bar_h * 0.5

                if val >= 0.08 and self._mode != "stopping":
                    col = QColor(active_col)
                    if self._mode == "processing":
                        shimmer = 0.72 + 0.28 * math.sin(self._phase * 1.4 - idx * 0.35)
                        col.setAlpha(int(255 * min(1.0, max(0.45, shimmer))))
                    else:
                        alpha = 160 + int(95 * min(1.0, val * 1.3))
                        col.setAlpha(min(255, alpha))
                else:
                    col = idle_col

                painter.setBrush(col)
                radius = min(bar_w * 0.5, bar_h * 0.5)
                painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), radius, radius)
        finally:
            painter.end()
