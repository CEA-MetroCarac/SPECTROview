"""Performance regression benchmarks for virtualized VDataframeTable on 16.8M-cell maps."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt

from spectroview.view.components.lists.v_dataframe_table import (
    TableEditPolicy,
    VDataframeTable,
)


def test_large_hyperspectral_map_load_sort_and_stats(qapp):
    """Ensure 16,384 x 1,026 hyperspectral map renders, sorts, and computes stats smoothly."""
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(16384, 1024)).astype(np.float32)
    df = pd.DataFrame(mat, columns=[f"{400.0 + i:.1f}" for i in range(1024)], copy=False)
    df.insert(0, "Y", np.arange(16384, dtype=np.float64))
    df.insert(0, "X", np.arange(16384, dtype=np.float64))

    # Warmup widget/font metrics once
    warm = VDataframeTable(policy=TableEditPolicy.read_only(), frozen_columns=2)
    warm.set_dataframe(df.iloc[:10, :10], fill_colors=False)
    _ = warm.table_view.viewport().grab()
    warm.close()
    warm.deleteLater()

    tbl = VDataframeTable(policy=TableEditPolicy.read_only(), frozen_columns=2)
    tbl.resize(1000, 600)

    t0 = time.perf_counter()
    tbl.set_dataframe(df, fill_colors=False)
    _ = tbl.table_view.viewport().grab()
    load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    tbl.model.sort(10, Qt.AscendingOrder)
    sort_ms = (time.perf_counter() - t1) * 1000.0

    tbl.model.reset_sort()
    tbl.table_view.selectAll()
    t2 = time.perf_counter()
    stats = tbl.model.compute_selection_stats(list(tbl.table_view.selectionModel().selection()))
    stats_ms = (time.perf_counter() - t2) * 1000.0

    assert stats["total_cells"] == 16384 * 1026
    assert stats["numeric_count"] == 16384 * 1026
    # Generous CI margins (measured ~17ms load, ~1ms sort, ~37ms stats locally)
    assert load_ms < 250.0, f"load+paint too slow: {load_ms:.2f} ms"
    assert sort_ms < 50.0, f"zero-copy sort too slow: {sort_ms:.2f} ms"
    assert stats_ms < 350.0, f"vectorized selection stats too slow: {stats_ms:.2f} ms"

    tbl.close()
    tbl.deleteLater()
