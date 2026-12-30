"""Background QThread worker for heavy MVA computations (PCA, NMF, CLS)."""

from __future__ import annotations

import sys
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class MVAThread(QThread):
    """Execute a pure NumPy MVA task off the main Qt thread.

    All inputs passed into ``task_fn`` must be immutable/snapshotted arrays so the
    worker never reads or mutates ``SpectraStore`` or Qt widgets directly.
    """

    finished_ok = Signal(str, object)  # (method_key, result_object)
    failed = Signal(str, str)          # (method_key, error_message)

    def __init__(
        self,
        method: str,
        task_fn: Callable[[], Any],
        context: dict[str, Any] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        if sys.platform == "darwin":
            self.setStackSize(8 * 1024 * 1024)
        self.method = method
        self._task_fn = task_fn
        self.context: dict[str, Any] = dict(context or {})
        self._is_cancelled = False

    def cancel(self) -> None:
        """Mark this worker cancelled so stale results are ignored on completion."""
        self._is_cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._is_cancelled

    def run(self) -> None:
        try:
            result = self._task_fn()
        except Exception as exc:
            if not self._is_cancelled:
                self.failed.emit(self.method, str(exc))
            return
        if not self._is_cancelled:
            self.finished_ok.emit(self.method, result)
