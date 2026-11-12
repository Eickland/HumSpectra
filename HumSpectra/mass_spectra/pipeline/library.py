"""
Библиотека формул-кандидатов для приписывания пиков (ионы заданного режима).

Строится через brutto.brutto_gen с правилами (0.25 < H/C < 2.2, O/C < 1, DBE−O <= 10,
азотная чётность). Диапазоны элементов в brutto_gen — полуинтервалы: {'N': (0, 2)} даёт N = 0–1.
"""
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..brutto import brutto as ms_brutto

ELECTRON = 0.00054858
PROTON_H = 1.007825
C13_DELTA = 1.0033548
S34_DELTA = 1.995796
C13_ABUNDANCE = 0.0107      # доля 13C на атом C (отношение M+1/M ≈ 0.0107·C)
S34_ABUNDANCE = 0.0447      # отношение 34S/32S на атом S

# C 4–50, H 4–100, O 0–25, N 0–1, S 0–1 (полуинтервалы brutto_gen)
DEFAULT_ELEMENTS: Dict[str, Tuple[int, int]] = {"C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 2), "S": (0, 2)}


def ion_shift(sign: str = "-") -> float:
    """Масса, которую нужно вычесть из нейтральной массы, чтобы получить m/z иона (z = 1)."""
    if sign == "-":
        return PROTON_H - ELECTRON
    if sign == "+":
        return -(PROTON_H - ELECTRON)
    if sign == "0":
        return 0.0
    raise ValueError('sign должен быть "-", "+" или "0"')


@lru_cache(maxsize=8)
def _library_cached(elems_key: Tuple, sign: str) -> pd.DataFrame:
    elems = dict(elems_key)
    t = ms_brutto.brutto_gen(elems, rules=True).reset_index(drop=True)
    for el in "CHONS":
        if el not in t:
            t[el] = 0
    t["mz"] = t["mass"] - ion_shift(sign)
    return t.sort_values("mz").reset_index(drop=True)


def formula_library(elements: Optional[Dict[str, Tuple[int, int]]] = None, sign: str = "-") -> pd.DataFrame:
    """
    Таблица формул: колонки C, H, O, N, S, mass (нейтральная), mz (ион, z = 1), отсортирована по mz.
    """
    elems = DEFAULT_ELEMENTS if elements is None else elements
    return _library_cached(tuple(sorted(elems.items())), sign).copy()


def cho_subset(library: pd.DataFrame) -> pd.DataFrame:
    """Формулы CHO с O >= 1 — калибранты."""
    m = (library["O"] >= 1)
    for el in ("N", "S"):
        if el in library:
            m &= library[el] == 0
    return library[m].reset_index(drop=True)


def nearest(ref: np.ndarray, x: np.ndarray):
    """Ближайшее значение отсортированного ref для каждого x: (индекс, ошибка ppm = (x − ref)/ref·1e6)."""
    ref = np.asarray(ref, float)
    x = np.asarray(x, float)
    i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
    j = np.where(np.abs(ref[i - 1] - x) < np.abs(ref[i] - x), i - 1, i)
    return j, (x - ref[j]) / ref[j] * 1e6


def brutto_string(c, h, o, n=0, s=0) -> str:
    """Запись формулы в стиле HumSpectra (C, H, N, O, S)."""
    return f"C{c}H{h}" + (f"N{n}" if n else "") + (f"O{o}" if o else "") + (f"S{s}" if s else "")
