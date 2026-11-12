"""
Сравнение групп проб по дескрипторам: медианы, Манн–Уитни, δ Клиффа, поправка Бенджамини–Хохберга.
"""
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """δ Клиффа: P(a > b) − P(a < b), от −1 до 1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def benjamini_hochberg(p: Sequence[float]) -> np.ndarray:
    """q-значения Бенджамини–Хохберга (nan сохраняются)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    if len(pv):
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty(len(pv)); out[o] = np.clip(r, 0, 1)
        q[ok] = out
    return q


def compare_groups(table: pd.DataFrame, group_col: str, groups: Optional[Sequence[str]] = None,
                   columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """
    Попарное сравнение двух групп по каждой числовой колонке.

    Return
    ------
    pd.DataFrame: descriptor, n_<a>, n_<b>, median_<a>, median_<b>, iqr_<a>, iqr_<b>, U, p (двусторонний Манн–Уитни),
    q (Бенджамини–Хохберг по всем строкам), cliffs_delta (> 0 — значения в группе a больше)
    """
    if groups is None:
        groups = list(pd.unique(table[group_col]))
    if len(groups) != 2:
        raise ValueError("нужно ровно две группы")
    ga, gb = groups
    if columns is None:
        columns = [c for c in table.select_dtypes("number").columns if c != group_col]
    rows = []
    for col in columns:
        a = table.loc[table[group_col] == ga, col].dropna().to_numpy(float)
        b = table.loc[table[group_col] == gb, col].dropna().to_numpy(float)
        if len(a) < 2 or len(b) < 2 or (np.ptp(np.concatenate([a, b])) == 0):
            U, p = np.nan, np.nan
        else:
            U, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"descriptor": col, f"n_{ga}": len(a), f"n_{gb}": len(b),
                     f"median_{ga}": np.median(a) if len(a) else np.nan, f"median_{gb}": np.median(b) if len(b) else np.nan,
                     f"iqr_{ga}": np.subtract(*np.percentile(a, [75, 25])) if len(a) else np.nan,
                     f"iqr_{gb}": np.subtract(*np.percentile(b, [75, 25])) if len(b) else np.nan,
                     "U": U, "p": p, "cliffs_delta": cliffs_delta(a, b)})
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"])
    return out
