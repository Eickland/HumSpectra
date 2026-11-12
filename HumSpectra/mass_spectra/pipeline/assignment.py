"""
Приписывание формул пикам, изотопологи 13C/34S и пометка повторов.
"""
import numpy as np
import pandas as pd

from .library import C13_ABUNDANCE, C13_DELTA, S34_ABUNDANCE, S34_DELTA, brutto_string, nearest

ELEMENTS = ("C", "H", "O", "N", "S")


def adaptive_tolerance(sigma_ppm: float, k: float = 3.0, tol_min: float = 0.5, tol_max: float = 1.0) -> float:
    """Окно приписывания по точности спектра: k·σ в пределах [tol_min, tol_max] ppm (nan σ → tol_min)."""
    if sigma_ppm is None or not np.isfinite(sigma_ppm):
        return tol_min
    return float(np.clip(k * sigma_ppm, tol_min, tol_max))


def assign_nearest(mz_cal: np.ndarray, library: pd.DataFrame, tol_ppm: float) -> pd.DataFrame:
    """
    Ближайшая формула библиотеки в окне ±tol_ppm для каждого пика.

    Return
    ------
    pd.DataFrame (по строке на пик): C, H, O, N, S (0 — не приписан), theo_mz, err_ppm, assigned, n_candidates
    (сколько формул библиотеки попадает в окно), formula
    """
    ref = library["mz"].to_numpy(float)
    mz_cal = np.asarray(mz_cal, float)
    j, e = nearest(ref, mz_cal)
    asg = np.abs(e) <= tol_ppm
    lo = np.searchsorted(ref, mz_cal * (1 - tol_ppm * 1e-6))
    hi = np.searchsorted(ref, mz_cal * (1 + tol_ppm * 1e-6))
    out = pd.DataFrame({el: np.where(asg, library[el].to_numpy()[j], 0).astype(int) for el in ELEMENTS})
    out["theo_mz"] = np.where(asg, ref[j], np.nan)
    out["err_ppm"] = np.where(asg, e, np.nan)
    out["assigned"] = asg
    out["n_candidates"] = np.where(asg, hi - lo, 0)
    out["formula"] = [brutto_string(*t) if a else "" for t, a in zip(out[list(ELEMENTS)].itertuples(index=False), asg)]
    return out


def label_isotopes(table: pd.DataFrame, mz_col: str = "mz_cal", int_col: str = "intensity", noise_col: str = "noise",
                   ppm: float = 1.0, ratio_range=(0.33, 3.0), visible_sn: float = 8.0) -> pd.DataFrame:
    """
    Изотопологи: пик на +1.00336 Да (13C) или +1.99580 Да (34S) от пика с формулой, с отношением интенсивностей
    в ratio_range от ожидаемого (0.0107·C или 0.0447·S), помечается isotope = '13C' / '34S', parent = индекс
    моноизотопного пика, и теряет собственную формулу. Пики обходятся по возрастанию массы.
    Для формул с S добавляется S34_check: confirmed / absent (34S должен быть виден, visible_sn·шум, но не найден) /
    not visible.
    """
    t = table.copy()
    t["isotope"] = ""
    t["parent"] = -1
    mz = t[mz_col].to_numpy(float)
    I = t[int_col].to_numpy(float)
    order = np.argsort(mz)
    ms = mz[order]
    assigned = t["assigned"].to_numpy().copy()
    iso = np.full(len(t), "", dtype=object)
    parent = np.full(len(t), -1)
    for i in order:
        if not assigned[i] or iso[i]:
            continue
        for delta, nat, el, lab in ((C13_DELTA, C13_ABUNDANCE, "C", "13C"), (S34_DELTA, S34_ABUNDANCE, "S", "34S")):
            na = t.at[t.index[i], el]
            if na == 0:
                continue
            target = mz[i] + delta
            q = int(np.clip(np.searchsorted(ms, target), 1, len(ms) - 1))
            if abs(ms[q - 1] - target) < abs(ms[q] - target):
                q -= 1
            k = order[q]
            if abs(ms[q] - target) / target * 1e6 <= ppm and k != i:
                exp = nat * na
                if ratio_range[0] * exp <= I[k] / I[i] <= ratio_range[1] * exp:
                    iso[k], parent[k], assigned[k] = lab, i, False
    t["isotope"], t["parent"] = iso, parent
    lost = (t["assigned"].to_numpy() & ~assigned)
    for el in ELEMENTS:
        t.loc[lost, el] = 0
    t.loc[lost, ["theo_mz", "err_ppm"]] = np.nan
    t.loc[lost, "formula"] = ""
    t.loc[lost, "n_candidates"] = 0
    t["assigned"] = assigned
    s34 = np.full(len(t), "", dtype=object)
    has34 = set(parent[iso == "34S"])
    noise = t[noise_col].to_numpy(float)
    for i in np.where(assigned & (t["S"].to_numpy() > 0))[0]:
        exp = S34_ABUNDANCE * t["S"].iat[i] * I[i]
        s34[i] = "confirmed" if i in has34 else ("absent" if exp >= visible_sn * noise[i] else "not visible")
    t["S34_check"] = s34
    return t


def mark_duplicates(table: pd.DataFrame) -> pd.Series:
    """Одна формула — один пик: при повторе формулы True у всех пиков, кроме самого интенсивного."""
    a = table[table["assigned"]]
    dup = a.duplicated("formula", keep=False)
    out = pd.Series(False, index=table.index)
    if dup.any():
        best = a[dup].groupby("formula")["intensity"].idxmax()
        out.loc[a[dup].index.difference(best.values)] = True
    return out
