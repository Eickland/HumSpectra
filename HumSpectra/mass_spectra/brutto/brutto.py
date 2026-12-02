"""Генерация брутто-формул (CHONS) без legacy-зависимостей.

Выделено из старого mass_spectra.brutto; новый pipeline использует только
brutto_gen с правилами. Таблица элементов — element_table.csv рядом.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_DEFAULT_ELEMS = {"C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 4), "S": (0, 3)}


@lru_cache(maxsize=1)
def _elements_table() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).with_name("element_table.csv"))


def _process_elems(elems) -> Dict[str, Tuple[int, int]]:
    if elems is None:
        return dict(_DEFAULT_ELEMS)
    if isinstance(elems, dict):
        return dict(elems)
    raise TypeError(f"expected dict or None, got {type(elems)}")


def _element_masses(elems) -> np.ndarray:
    table = _elements_table()
    out = []
    for el in elems:
        if "_" not in el:
            t = table.loc[table["element"] == el].sort_values("abundance", ascending=False)
            out.append(float(t.iloc[0]["mass"]))
        else:
            t = table.loc[table["element_isotop"] == el]
            out.append(float(t.iloc[0]["mass"]))
    return np.array(out, float)


def _filter_by_rules(gdf: pd.DataFrame) -> pd.DataFrame:
    if not {"C", "H", "O"}.issubset(gdf.columns):
        raise ValueError("rules require C, H, O")
    t = gdf.copy()
    hc = t["H"] / t["C"]
    oc = t["O"] / t["C"]
    n = t["N"] if "N" in t else 0
    dbe_o = 1.0 + t["C"] - 0.5 * t["H"] + 0.5 * n - t["O"]
    keep = (hc > 0.25) & (hc < 2.2) & (oc < 1.0) & (dbe_o <= 10)
    if "N" in t:
        keep &= ((t["H"] + t["N"]) % 2) == 0
    return t.loc[keep]


def brutto_gen(elems: Optional[Dict[str, Tuple[int, int]]] = None,
               rules: bool = True) -> pd.DataFrame:
    working = _process_elems(elems)
    table = _elements_table()
    arrays, masses = [], []
    for el, (lo, hi) in working.items():
        arrays.append(np.arange(lo, hi))
        if "_" not in el:
            row = table.loc[table["element"] == el].sort_values("abundance", ascending=False).iloc[0]
        else:
            row = table.loc[table["element_isotop"] == el].iloc[0]
        masses.append(float(row["mass"]))
    grid = np.array(np.meshgrid(*arrays)).T.reshape(-1, len(arrays))
    gdf = pd.DataFrame(grid, columns=list(working))
    if rules:
        gdf = _filter_by_rules(gdf)
    gdf["mass"] = np.round(gdf.multiply(np.array(masses)).sum(axis=1), 6)
    return gdf.sort_values("mass").reset_index(drop=True)


def gen_from_brutto(table: pd.DataFrame) -> pd.DataFrame:
    masses = _element_masses(table.columns.tolist())
    table = table.copy()
    table["calc_mass"] = np.round(table.multiply(masses).sum(axis=1), 6)
    table.loc[table["calc_mass"] == 0, "calc_mass"] = np.nan
    return table
