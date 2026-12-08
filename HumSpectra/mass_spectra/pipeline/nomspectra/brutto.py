"""Порт ``nomspectra/brutto.py`` → HumSpectra.

[NOM-SRC: brutto.py:37-478] ``brutto_gen``, ``_merge_isotopes``,
``get_elements_masses``, ``gen_from_brutto``, ``elements_table``.

Таблица изотопов берётся из уже существующего в HumSpectra файла
``mass_spectra/brutto/element_table.csv`` (те же 286 изотопов, что в
``nomspectra.brutto.elements_table``), поэтому дублирования данных нет.

Отличия от ``HumSpectra.mass_spectra.brutto.brutto.brutto_gen`` (намеренные):
диапазоны по умолчанию N 0–3, S 0–2 как в NOMspectra, слияние изотопов
(``C_13`` → ``C``) перед проверкой правил и кэш по порядку элементов.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...brutto.brutto import _element_masses, _elements_table

# [NOM-SRC: brutto.py:61] значения по умолчанию NOMspectra (верхняя граница не включается)
DEFAULT_ELEMENTS: Dict[str, Tuple[int, int]] = {
    "C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 4), "S": (0, 3),
}


def elements_table() -> pd.DataFrame:
    """[NOM-SRC: brutto.py:179-475 elements_table] Точные массы и изотопы.

    Возвращает таблицу HumSpectra (``element_table.csv``): колонки
    ``element, mass, abundance, isotop, element_isotop``.
    """
    return _elements_table()


def _element_mass(table: pd.DataFrame, el: str) -> float:
    """[NOM-SRC: brutto.py:67-74] Масса элемента: самый обильный изотоп либо изотоп по имени."""
    if "_" not in el:
        temp = table.loc[table["element"] == el].sort_values("abundance", ascending=False)
        return float(temp.iloc[0]["mass"])
    temp = table.loc[table["element_isotop"] == el]
    return float(temp.iloc[0]["mass"])


def _merge_isotopes(gdf: pd.DataFrame) -> pd.DataFrame:
    """[NOM-SRC: brutto.py:111-128 _merge_isotopes] Изотопы складываются в основной элемент."""
    for el in gdf:
        res = el.split("_")
        if len(res) == 2:
            if res[0] not in gdf:
                gdf[res[0]] = 0
            gdf[res[0]] = gdf[res[0]] + gdf[el]
            gdf = gdf.drop(columns=[el])
    return gdf


@lru_cache(maxsize=64)
def _brutto_gen_cached(elems_key: Tuple[Tuple[str, int, int], ...],
                       rules: bool) -> pd.DataFrame:
    elems = {el: (lo, hi) for el, lo, hi in elems_key}
    elems_mass_table = elements_table()
    elems_arr = []
    elems_dict: Dict[str, float] = {}
    for el in elems:
        elems_arr.append(np.array(range(elems[el][0], elems[el][1])))
        elems_dict[el] = _element_mass(elems_mass_table, el)

    t = np.array(np.meshgrid(*elems_arr)).T.reshape(-1, len(elems_arr))
    gdf = pd.DataFrame(t, columns=list(elems_dict.keys()))

    if rules:
        temp = _merge_isotopes(gdf.copy())

        if "C" not in temp or "H" not in temp or "O" not in temp:
            raise Exception("For applying rules in brutto must be CHO elements or their isotopes")

        temp["H/C"] = temp["H"] / temp["C"]
        temp["O/C"] = temp["O"] / temp["C"]
        gdf = gdf.loc[(temp["H/C"] < 2.2) & (temp["H/C"] > 0.25) & (temp["O/C"] < 1)]

        if "N" not in temp:
            temp["N"] = 0

        temp["DBE-O"] = 1.0 + temp["C"] - 0.5 * temp["H"] + 0.5 * temp["N"] - temp["O"]
        gdf = gdf.loc[temp["DBE-O"] <= 10]

        if "N" in temp:
            temp["parity"] = (temp["H"] + temp["N"]) % 2
            gdf = gdf.loc[temp["parity"] == 0]

    masses = np.array(list(elems_dict.values()))
    gdf = gdf.copy()
    gdf["mass"] = np.round(gdf.multiply(masses).sum(axis=1), 6)
    gdf = gdf.sort_values("mass").reset_index(drop=True)
    return gdf


def brutto_gen(elems: Optional[Dict[str, Tuple[int, int]]] = None,
               rules: bool = True) -> pd.DataFrame:
    """[NOM-SRC: brutto.py:37-109 brutto_gen] Таблица брутто-формул и их масс.

    ``elems`` — полуинтервалы ``{элемент: (lo, hi)}``; изотопы задаются как
    ``C_13`` и сливаются в ``C`` при ``rules=True``. Возвращает копию, чтобы
    вызывающий код не портил кэш.
    """
    working = dict(DEFAULT_ELEMENTS if elems is None else elems)
    key = tuple((el, int(lo), int(hi)) for el, (lo, hi) in working.items())
    return _brutto_gen_cached(key, bool(rules)).copy()


def get_elements_masses(elems: Sequence[str]) -> np.ndarray:
    """[NOM-SRC: brutto.py:130-155 get_elements_masses] Массы для списка элементов."""
    return _element_masses(list(elems))


def gen_from_brutto(table: pd.DataFrame) -> pd.DataFrame:
    """[NOM-SRC: brutto.py:157-177 gen_from_brutto] ``calc_mass`` из столбцов элементов."""
    masses = get_elements_masses(list(table.columns))
    table = table.copy()
    table["calc_mass"] = np.round(table.multiply(masses).sum(axis=1), 6)
    table.loc[table["calc_mass"] == 0, "calc_mass"] = np.nan
    return table
