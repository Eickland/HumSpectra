"""Нативное TMDS-приписывание HumSpectra (Total Mass Difference Statistics).

Принципы NOMspectra ``Tmds.calc/assign`` и ``assign_by_tmds`` сохранены, но
расчёт идёт в **нейтральной массе**:

    M = (mz + shift) * z
    theo_mz = M_formula / z - shift

Поэтому разности TMDS и ¹³C-фильтр не зависят от заряда, а `charge` пишется
непосредственно в контракт v2. Не импортирует ``nomspectra``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..brutto import brutto as ms_brutto
from .assignment import mark_duplicates
from .library import C13_DELTA, brutto_string, ion_shift, nearest

ELEMENTS = ("C", "H", "O", "N", "S")
_ELEM_MASS = {"C": 12.0, "H": 1.007825, "O": 15.994915, "N": 14.003074, "S": 31.972071}
DEFAULT_DIFF = {"C": (-1, 20), "H": (-4, 40), "O": (-1, 20), "N": (-1, 2)}


def _neutral(mz: np.ndarray, charge: np.ndarray, shift: float) -> np.ndarray:
    return (np.asarray(mz, float) + shift) * np.asarray(charge, float)


def _formula_mass(elems: Dict[str, np.ndarray]) -> np.ndarray:
    total = np.zeros_like(next(iter(elems.values())), dtype=float)
    for el in ELEMENTS:
        arr = elems.get(el)
        if arr is not None:
            total = total + arr * _ELEM_MASS[el]
    return total


def mass_diff_histogram(masses: np.ndarray, max_delta: float = 300.0,
                        step: float = 0.001) -> pd.DataFrame:
    """Гистограмма положительных разностей масс (нейтральных), шаг 0.001 Да."""
    m = np.sort(np.asarray(masses, float))
    n = len(m)
    if n < 2:
        return pd.DataFrame({"mass": [], "intensity": []})
    nbin = int(np.ceil(max_delta / step)) + 2
    counts = np.zeros(nbin, dtype=float)
    for i in range(n):
        hi = int(np.searchsorted(m, m[i] + max_delta, side="right"))
        if hi <= i + 1:
            continue
        d = m[i + 1:hi] - m[i]
        d = d[(d > 0) & (d <= max_delta)]
        if d.size:
            idx = np.rint(d / step).astype(int)
            np.add.at(counts, idx, 1.0)
    grid = np.arange(nbin, dtype=float) * step
    intensity = counts / n
    intensity[0] = 0.0
    return pd.DataFrame({"mass": grid, "intensity": intensity})


def build_tmds(neutral_masses: np.ndarray, p: float = 0.2, wide: int = 10,
               max_delta: float = 300.0) -> pd.DataFrame:
    """TMDS-спектр разностей: пики гистограммы с prominence и порогом ``p``."""
    hist = mass_diff_histogram(neutral_masses, max_delta=max_delta)
    if len(hist) < 3 or hist["intensity"].max() <= 0:
        return pd.DataFrame({"mass": [], "intensity": []})
    peaks, _ = find_peaks(hist["intensity"].to_numpy(float), distance=wide,
                          prominence=p / 2)
    rows = []
    inten = hist["intensity"].to_numpy(float)
    for peak in peaks:
        prob = float(inten[max(0, peak - 5):peak + 6].sum())
        if prob > p:
            rows.append((float(hist["mass"].iat[peak]), prob))
    return pd.DataFrame(rows, columns=["mass", "intensity"])


def assign_diff_formulas(tmds: pd.DataFrame, tmds_error: float = 0.001,
                         brutto_dict: Optional[Dict[str, Tuple[int, int]]] = None,
                         max_num: Optional[int] = None) -> pd.DataFrame:
    """Формулы разностей: ближайшая брутто-формула в пределах ``tmds_error`` Да."""
    if len(tmds) == 0:
        return pd.DataFrame(columns=["mass", "intensity", "calc_mass", *ELEMENTS])
    gen = ms_brutto.brutto_gen(dict(brutto_dict or DEFAULT_DIFF), rules=False)
    for el in ELEMENTS:
        if el not in gen.columns:
            gen[el] = 0
    gen = gen.loc[gen["mass"] > 0].sort_values("mass").reset_index(drop=True)
    if len(gen) < 2:
        return pd.DataFrame(columns=["mass", "intensity", "calc_mass", *ELEMENTS])
    ref = gen["mass"].to_numpy(float)
    target = tmds["mass"].to_numpy(float)
    j, _ = nearest(ref, target)
    ok = np.abs(ref[j] - target) <= tmds_error
    out = tmds.loc[ok].copy().reset_index(drop=True)
    if len(out) == 0:
        return pd.DataFrame(columns=["mass", "intensity", "calc_mass", *ELEMENTS])
    j = j[ok]
    out["calc_mass"] = ref[j]
    for el in ELEMENTS:
        out[el] = gen[el].to_numpy()[j]
    if max_num is not None and len(out) > max_num:
        out = out.sort_values("intensity", ascending=False).head(int(max_num))
        out = out.sort_values("mass").reset_index(drop=True)
    return out


def _valid_combination(elems: Dict[str, np.ndarray], mode: str = "basic") -> np.ndarray:
    ok = np.ones(len(elems["C"]), dtype=bool)
    for el in ELEMENTS:
        ok &= np.asarray(elems[el]) >= 0
    if mode == "basic":
        ok &= np.asarray(elems["C"]) >= 1
    return ok


def _c13_flags(mz: np.ndarray, charge: np.ndarray, idx: np.ndarray,
               ppm: float) -> np.ndarray:
    """Масс-фильтр ¹³C: пик ``mz + C13_DELTA/z`` существует в пределах ppm."""
    order = np.argsort(mz)
    ms = mz[order]
    flags = np.zeros(len(idx), dtype=bool)
    for k, i in enumerate(idx):
        z = int(charge[i]) if charge[i] >= 1 else 1
        target = float(mz[i]) + C13_DELTA / z
        j, e = nearest(ms, np.array([target]))
        flags[k] = abs(float(e[0])) <= ppm and order[j[0]] != i
    return flags


def enrich_by_tmds(table: pd.DataFrame, params, sign: str = "-",
                   charge_max: Optional[int] = None) -> Tuple[pd.DataFrame, dict]:
    """TMDS-обогащение существующей таблицы; возвращает ``(table, report)``."""
    out = table.copy()
    if "assigned" not in out.columns:
        raise ValueError("tmds: table must contain assigned")
    mz_col = "mz_cal" if "mz_cal" in out.columns else ("mz" if "mz" in out.columns else None)
    if mz_col is None:
        raise ValueError("tmds: table must contain mz_cal or mz")
    if "charge" not in out.columns:
        out["charge"] = 0
    out["charge"] = pd.to_numeric(out["charge"], errors="coerce").fillna(0).astype(int)
    out["assigned"] = out["assigned"].fillna(False).astype(bool)
    if "formula" not in out.columns:
        out["formula"] = ""
    out["formula"] = out["formula"].fillna("").astype(str)
    for el in ELEMENTS:
        if el not in out.columns:
            out[el] = 0
        out[el] = pd.to_numeric(out[el], errors="coerce").fillna(0).astype(int)
    out["intensity"] = pd.to_numeric(out["intensity"], errors="coerce").fillna(0.0)
    out["duplicate_formula"] = mark_duplicates(out)

    mz = out[mz_col].to_numpy(float)
    charge = out["charge"].to_numpy(int)
    assigned = out["assigned"].to_numpy(bool)
    formula = out["formula"].to_numpy()
    intensity = out["intensity"].to_numpy(float)

    anchors = np.where(assigned & (formula != "") & (charge >= 1))[0]
    report: dict = {"status": "ok", "anchors": int(len(anchors)), "tmds": 0,
                    "added": 0, "fallback": False, "c13_filtered": 0}
    if len(anchors) < 2:
        report["status"] = "too_few_anchors"
        return out, report

    if params.c13_filter:
        flags = _c13_flags(mz, charge, anchors, params.c13_ppm)
        report["c13_filtered"] = int((~flags).sum())
        anchors = anchors[flags]
        if len(anchors) < 2:
            report["status"] = "too_few_c13_anchors"
            return out, report

    # max_anchors: сильнейшие якоря; ограничение производительности
    if len(anchors) > params.max_anchors:
        keep = np.argsort(intensity[anchors])[::-1][: params.max_anchors]
        anchors = anchors[keep]
    report["anchors_used"] = int(len(anchors))

    shift = ion_shift(sign)
    neutral = _neutral(mz[anchors], charge[anchors], shift)
    order = np.argsort(neutral)
    anchors = anchors[order]
    neutral = neutral[order]
    anchor_elems = {el: out[el].to_numpy(int)[anchors] for el in ELEMENTS}

    tmds = build_tmds(neutral, p=params.p, wide=params.wide, max_delta=params.max_delta)
    if len(tmds) == 0:
        report["status"] = "empty_tmds"
        return out, report
    tmds = assign_diff_formulas(tmds, tmds_error=params.tmds_error,
                                brutto_dict=params.tmds_brutto_dict,
                                max_num=params.tmds_max_num)
    if len(tmds) == 0:
        report["status"] = "no_diff_formulas"
        return out, report
    report["tmds"] = int(len(tmds))

    zmax = int(charge_max if charge_max is not None else
               (params.charge_max if params.charge_max is not None else 1))
    zmax = max(1, min(zmax, 10))
    idx = np.where(~assigned)[0]
    if len(idx) == 0:
        report["status"] = "no_unassigned"
        return out, report

    diff_mass = tmds["mass"].to_numpy(float)
    diff_elems = {el: tmds[el].to_numpy(int) for el in ELEMENTS}
    best_ppm = np.full(len(idx), np.inf)
    best_z = np.zeros(len(idx), dtype=int)
    best_anchor = np.zeros(len(idx), dtype=int)
    best_diff = np.zeros(len(idx), dtype=int)

    for z in range(1, zmax + 1):
        mc = _neutral(mz[idx], np.full(len(idx), z), shift)
        for di in range(len(tmds)):
            target = mc - diff_mass[di]
            j, e = nearest(neutral, target)
            ok = np.abs(e) <= params.rel_error
            if not ok.any():
                continue
            combo = {el: diff_elems[el][di] + anchor_elems[el][j] for el in ELEMENTS}
            valid = _valid_combination(combo, params.formula_check)
            better = ok & valid & (np.abs(e) < np.abs(best_ppm))
            if better.any():
                best_ppm[better] = e[better]
                best_z[better] = z
                best_anchor[better] = j[better]
                best_diff[better] = di

    take = np.isfinite(best_ppm)
    added = 0
    if take.any():
        rows = idx[take]
        z = best_z[take]
        combo = {el: diff_elems[el][best_diff[take]] + anchor_elems[el][best_anchor[take]]
                 for el in ELEMENTS}
        mass = _formula_mass(combo)
        theo = mass / z - shift
        for k, i in enumerate(rows):
            out.at[i, "assigned"] = True
            out.at[i, "charge"] = int(z[k])
            for el in ELEMENTS:
                out.at[i, el] = int(combo[el][k])
            out.at[i, "formula"] = brutto_string(
                int(combo["C"][k]), int(combo["H"][k]), int(combo["O"][k]),
                int(combo["N"][k]), int(combo["S"][k]))
            out.at[i, "theo_mz"] = float(theo[k])
            out.at[i, "err_ppm"] = float((mz[i] - theo[k]) / theo[k] * 1e6)
            out.at[i, "n_candidates"] = 1
            out.at[i, "isotope"] = ""
            out.at[i, "parent"] = -1
            out.at[i, "S34_check"] = ""
        added = int(take.sum())

    # дубликаты по (formula, charge) — как в контракте v2
    out["duplicate_formula"] = mark_duplicates(out)
    report["added"] = added
    report["charges"] = {str(int(z)): int((best_z[take] == z).sum()) for z in range(1, zmax + 1)}
    return out, report
