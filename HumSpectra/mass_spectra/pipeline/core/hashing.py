"""Детерминированные хэши для провенанса: JSON, массивы, файлы, таблицы."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np
import pandas as pd


def _json_default(o: Any):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def canonical_json(obj: Any) -> str:
    """Канонический JSON: сортировка ключей, без пробелов, NaN запрещён."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False, default=_json_default)


def hash_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def hash_bytes(data: Union[bytes, bytearray, memoryview]) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def hash_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_array(arr: Any) -> str:
    """Хэш массива: dtype, shape и C-порядок байт. NaN и -0.0 канонизируются."""
    a = np.asarray(arr)
    if a.dtype.kind == "O":
        raise TypeError("hash_array: object arrays are not supported")
    if a.dtype.kind == "f":
        a = a.astype("<f8", copy=True)
        if a.size:
            a[np.isnan(a)] = np.nan
            a[a == 0.0] = 0.0
    elif a.dtype.kind == "c":
        a = a.astype("<c16", copy=False)
    elif a.dtype.kind == "i":
        a = a.astype("<i8", copy=False)
    elif a.dtype.kind == "u":
        a = a.astype("<u8", copy=False)
    elif a.dtype.kind == "b":
        a = a.astype(np.uint8, copy=False)
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode("ascii"))
    h.update(str(a.shape).encode("ascii"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def hash_arrays(*arrays: Any) -> str:
    """Хэш последовательности массивов (порядок важен)."""
    h = hashlib.sha256()
    h.update(str(len(arrays)).encode("ascii"))
    for a in arrays:
        h.update(hash_array(a).encode("ascii"))
    return h.hexdigest()


def _cell(v: Any) -> str:
    """Скаляр в каноническую строку; NaN/NA -> пустая строка."""
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", "replace")
    if isinstance(v, (np.bool_, bool)):
        return "1" if bool(v) else "0"
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (np.floating, float)):
        x = float(v)
        if math.isnan(x):
            return ""
        if x == 0.0:
            x = 0.0
        return repr(x)
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return v.isoformat()
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def hash_frame(df: pd.DataFrame, sort_rows: bool = True) -> str:
    """Канонический хэш таблицы: сортировка колонок и (опционально) строк."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("hash_frame: expected pandas.DataFrame")
    if df.columns.duplicated().any():
        raise ValueError("hash_frame: duplicate columns")
    cols = sorted(df.columns)
    h = hashlib.sha256()
    h.update(("|".join(f"{c}:{df[c].dtype}" for c in cols)).encode("utf-8"))
    rows = ["\x1f".join(_cell(v) for v in row)
            for row in df[cols].itertuples(index=False, name=None)]
    if sort_rows:
        rows.sort()
    for row in rows:
        h.update(row.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def hash_obj(obj: Any) -> str:
    """Универсальный хэш: DataFrame -> hash_frame, ndarray -> hash_array, остальное -> hash_json."""
    if isinstance(obj, pd.DataFrame):
        return hash_frame(obj)
    if isinstance(obj, np.ndarray):
        return hash_array(obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return hash_bytes(obj)
    if isinstance(obj, Path):
        return hash_file(obj)
    return hash_json(obj)
