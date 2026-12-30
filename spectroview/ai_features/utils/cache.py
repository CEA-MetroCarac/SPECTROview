"""spectroview/ai_features/utils/cache.py

Thread-safe bounded LRU cache and fast deterministic content fingerprints for
DataFrames and ``MapData`` spectral arrays.

Pure Python / NumPy / pandas — zero Qt or heavy scientific SDK imports.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Hashable, Optional

import numpy as np
import pandas as pd


class BoundedLRUCache:
    """Thread-safe LRU cache with fixed maximum entry count."""

    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = max(1, int(maxsize))
        self._data: "OrderedDict[Hashable, Any]" = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            val = self._data[key]
            if isinstance(val, (dict, list)):
                return copy.deepcopy(val)
            return val

    def set(self, key: Hashable, value: Any) -> None:
        stored = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = stored
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _hash_array(arr: Any, hasher: "hashlib._Hash", max_full_elems: int = 250_000) -> None:
    if arr is None:
        hasher.update(b"<none>")
        return
    a = np.asarray(arr)
    hasher.update(f"{a.shape}:{a.dtype}".encode("ascii"))
    if a.size == 0:
        return
    if a.size <= max_full_elems:
        contig = np.ascontiguousarray(a)
        hasher.update(contig.view(np.uint8).data)
    else:
        flat = a.ravel()
        step = max(1, flat.size // 4096)
        sample = np.ascontiguousarray(flat[::step])
        hasher.update(sample.view(np.uint8).data)
        hasher.update(np.ascontiguousarray(flat[-16:]).view(np.uint8).data)


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a deterministic content fingerprint for *df*.

    Detects shape, column-name, dtype, index, and cell-value mutations while
    staying fast on wide or long DataFrames.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{df.shape[0]}x{df.shape[1]}|".encode("ascii"))
    for col, dtype in zip(df.columns, df.dtypes):
        h.update(f"{col!r}:{dtype}|".encode("utf-8", errors="replace"))
    n_cells = df.shape[0] * df.shape[1]
    if n_cells > 0:
        try:
            if n_cells <= 100_000:
                idx_h = pd.util.hash_pandas_object(df.index, index=False).to_numpy()
                val_h = pd.util.hash_pandas_object(df, index=False).to_numpy()
                h.update(np.ascontiguousarray(idx_h).view(np.uint8).data)
                h.update(np.ascontiguousarray(val_h).view(np.uint8).data)
            else:
                stride = max(1, len(df) // 256)
                sub = pd.concat([df.iloc[::stride], df.iloc[-4:]]) if len(df) > 4 else df
                val_h = pd.util.hash_pandas_object(sub, index=True).to_numpy()
                h.update(np.ascontiguousarray(val_h).view(np.uint8).data)
                num_df = df.select_dtypes(include=[np.number])
                if not num_df.empty:
                    sums = num_df.sum(numeric_only=True, min_count=0).to_numpy(dtype=np.float64)
                    nans = num_df.isna().sum().to_numpy(dtype=np.int64)
                    h.update(np.ascontiguousarray(sums).view(np.uint8).data)
                    h.update(np.ascontiguousarray(nans).view(np.uint8).data)
        except Exception:
            # Fallback for unhashable object cells (lists/dicts inside cells)
            h.update(repr(df.head(5)).encode("utf-8", errors="replace"))
            h.update(repr(df.tail(5)).encode("utf-8", errors="replace"))
    return h.hexdigest()


def mapdata_fingerprint(md: Any) -> str:
    """Return a deterministic content fingerprint for a ``MapData`` object."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(getattr(md, "map_name", "")).encode("utf-8", errors="replace"))
    h.update(f"|{getattr(md, 'n_spectra', 0)}|".encode("ascii"))
    h.update(
        f"{getattr(md, 'range_min', None)}|{getattr(md, 'range_max', None)}|"
        f"{getattr(md, 'xcorrection_value', 0.0)}|{getattr(md, 'intensity_correction_factor', 1.0)}|".encode(
            "ascii"
        )
    )
    _hash_array(getattr(md, "x_axis", None), h)
    _hash_array(getattr(md, "y_matrix", None), h)
    _hash_array(getattr(md, "is_active", None), h)
    _hash_array(getattr(md, "coords", None), h)
    meta = getattr(md, "map_metadata", None)
    if meta:
        try:
            h.update(json.dumps(meta, sort_keys=True, default=str).encode("utf-8", errors="replace"))
        except Exception:
            h.update(repr(meta).encode("utf-8", errors="replace"))
    return h.hexdigest()


def coords_fingerprint(xs: Any, ys: Any, metadata: Optional[dict] = None) -> str:
    """Fast deterministic fingerprint for spatial map classification caching."""
    h = hashlib.blake2b(digest_size=16)
    _hash_array(xs, h)
    _hash_array(ys, h)
    if metadata:
        try:
            h.update(json.dumps(metadata, sort_keys=True, default=str).encode("utf-8", errors="replace"))
        except Exception:
            h.update(repr(metadata).encode("utf-8", errors="replace"))
    return h.hexdigest()
