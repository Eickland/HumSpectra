"""Мост между HumSpectra-формулами и дескрипторами NOMspectra.

[NOM-EXT] Позволяет считать NOMspectra-дескрипторы (`AI_nom`, `CRAM_nom`,
`DBE_AI`, `CAI`, `Ke`, `KMD`, `class_nom`, `brutto`) прямо по таблице формул
HumSpectra, не поднимая отдельный NOM-пайплайн и не заполняя ``ctx.nom``.

Определения, совпадающие с ``formula_metrics`` (`DBE`, `DBE-O`, `DBE-OC`,
`H/C`, `O/C`, `NOSC`), здесь не дублируются; новые колонки помечены суффиксом
``_nom`` там, где имя могло бы конфликтовать (`AI_nom`, `CRAM_nom`,
`class_nom`).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from .spectrum import NomSpectrum

ELEMENTS = ("C", "H", "O", "N", "S")
#: Колонки, которых нет в ``formula_metrics`` (добавляются этим мостом).
EXTRA_COLUMNS = ("DBE_AI", "CAI", "AI_nom", "CRAM_nom", "Ke", "KMD", "brutto", "class_nom")

def nom_descriptors_from_formulas(formulas: pd.DataFrame, how: Optional[str] = None,
                                  add_ai: bool = True, add_cram: bool = True,
                                  add_kendrick: bool = True, add_class: bool = True,
                                  add_brutto: bool = True) -> pd.DataFrame:
    """NOMspectra-дескрипторы по колонкам ``C,H,O,N,S`` (по одной строке на формулу).

    Parameters
    ----------
    formulas: pandas.DataFrame
        Таблица с ``C,H,O,N,S`` (``intensity`` необязательна).
    how: str | None
        Схема молекулярных классов NOMspectra (``kellerman``/``perminova``/
        ``laszakovits``); None — laszakovits.
    add_ai, add_cram, add_kendrick, add_class, add_brutto: bool
        Какие группы колонок добавлять.

    Return
    ------
    pandas.DataFrame
        Индекс совпадает с ``formulas.index``; колонки из :data:`EXTRA_COLUMNS`
        (только разрешённые флагами). ``class`` NOMspectra переименован в
        ``class_nom``, чтобы не конфликтовать с ``class_laszakovits``.
    """
    index = formulas.index
    empty = pd.DataFrame(index=index, columns=list(EXTRA_COLUMNS))
    if formulas is None or len(formulas) == 0:
        return empty

    missing = [c for c in ELEMENTS if c not in formulas.columns]
    if missing:
        raise ValueError(f"nom_descriptors_from_formulas: нужны колонки {missing}")

    table = pd.DataFrame({
        el: pd.to_numeric(formulas[el], errors="coerce").fillna(0).astype(int)
        for el in ELEMENTS
    })
    table["intensity"] = (pd.to_numeric(formulas["intensity"], errors="coerce").fillna(1.0)
                          if "intensity" in formulas.columns else 1.0)
    table["assign"] = True
    table["charge"] = 1

    spec = NomSpectrum(table=table).calc_mass()   # neutral calc_mass по формуле
    if add_ai:
        spec = spec.dbe_ai().cai()
        try:
            spec = spec.ai()
        except (ValueError, IndexError, ZeroDivisionError):
            # все CAI <= 0 → в NOMspectra ai() падает на пустом наборе finite
            spec.table["AI_nom"] = np.nan
    if add_cram:
        spec = spec.cram()
    if add_kendrick:
        spec = spec.kendrick()
    if add_class:
        spec = spec.mol_class(how=how)
    if add_brutto:
        spec = spec.brutto()

    out = pd.DataFrame(index=index)
    for col in ("DBE_AI", "CAI", "AI_nom", "CRAM_nom", "Ke", "KMD", "brutto"):
        if col in spec.table.columns:
            out[col] = spec.table[col].to_numpy()
    if "class" in spec.table.columns:
        out["class_nom"] = spec.table["class"].to_numpy()
    return out


def formulas_from_nom(table: pd.DataFrame, sign: str = "-") -> pd.DataFrame:
    """[NOM-EXT] Обратный мост: NOM-таблица → минимальная таблица формул HumSpectra.

    Возвращает колонки ``C,H,O,N,S,intensity,formula`` (по одной строке на
    приписанный пик, дедупликация по ``formula``). ``sign`` нужен только для
    вызывающего кода, который далее считает ``theo_mz``/``err_ppm``.
    """
    if table is None or len(table) == 0:
        return pd.DataFrame(columns=["C", "H", "O", "N", "S", "intensity", "formula"])
    assigned = table[table["assign"] == True] if "assign" in table.columns else table  # noqa: E712
    out = assigned[[c for c in ("C", "H", "O", "N", "S", "intensity") if c in assigned.columns]].copy()
    out["formula"] = (assigned["brutto"] if "brutto" in assigned.columns
                      else assigned.get("formula", ""))
    if "charge" in assigned.columns:
        out["charge"] = pd.to_numeric(assigned["charge"], errors="coerce").fillna(1).astype(int)
    out = out[out["formula"].astype(str).str.len() > 0]
    key = ["formula", "charge"] if "charge" in out.columns else ["formula"]
    return out.drop_duplicates(key).reset_index(drop=True)


def error_table_to_model(table: pd.DataFrame,
                         extrapolate: str = "clip") -> Callable[[np.ndarray], np.ndarray]:
    """[NOM-EXT] ``ErrorTable.table`` (mass, ppm) → ``CalibrationModel.predict``.

    NOMspectra хранит **поправку** ``ppm``: ``mass_new = mass·(1+ppm·1e-6)``;
    HumSpectra применяет ``mz_cal = mz/(1+p·1e-6)``, поэтому модель возвращает
    ``-ppm``. Вне диапазона карты: ``clip`` (постоянная крайняя поправка) или
    ``linear`` (линейная экстраполяция ``interp1d``).

    Parameters
    ----------
    table: pandas.DataFrame
        Колонки ``mass`` и ``ppm`` (как в ``ErrorTable.table``).
    extrapolate: ``clip`` | ``linear``
        Поведение за пределами диапазона масс карты.
    """
    if table is None or len(table) == 0:
        raise ValueError("error_table_to_model: пустая карта ошибок")
    if not {"mass", "ppm"} <= set(table.columns):
        raise ValueError("error_table_to_model: нужны колонки mass и ppm")
    x = np.asarray(table["mass"], dtype=float)
    y = -np.asarray(table["ppm"], dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < 2:
        raise ValueError("error_table_to_model: меньше двух конечных точек")
    order = np.argsort(x)
    x, y = x[order], y[order]
    if extrapolate == "linear":
        from scipy.interpolate import interp1d
        interp = interp1d(x, y, bounds_error=False, fill_value="extrapolate")

        def predict(mz):
            return np.asarray(interp(np.asarray(mz, dtype=float)), dtype=float)
    elif extrapolate == "clip":
        def predict(mz):
            return np.interp(np.asarray(mz, dtype=float), x, y)
    else:
        raise ValueError(f"error_table_to_model: unknown extrapolate={extrapolate!r}")
    return predict
