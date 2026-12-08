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


def assign_nearest(mz_cal: np.ndarray, library: pd.DataFrame, tol_ppm,
                   charge_max: int = 1) -> pd.DataFrame:
    """
    Ближайшая формула библиотеки в окне ±tol_ppm для каждого пика.

    ``charge_max`` — максимальный заряд иона: для каждого z проверяется
    ``theo_mz = mass/z − shift`` (``shift`` берётся из библиотеки, z = 1),
    выбирается ближайший кандидат; при равенстве ошибок — меньший заряд.
    ``tol_ppm`` — ppm в шкале m/z (скаляр или массив по пикам).

    Return
    ------
    pd.DataFrame (по строке на пик): C, H, O, N, S (0 — не приписан), theo_mz,
    err_ppm, assigned, charge (0 у неприписанных), n_candidates, formula.
    """
    if charge_max < 1:
        raise ValueError("charge_max must be >= 1")
    if "mass" not in library.columns:
        raise ValueError("library must contain neutral mass column")
    mass = library["mass"].to_numpy(float)
    shift = float(mass[0] - library["mz"].to_numpy(float)[0])
    mz_cal = np.asarray(mz_cal, float)
    n = len(mz_cal)
    tol = np.broadcast_to(np.asarray(tol_ppm, float), (n,)).astype(float)
    if (tol <= 0).any():
        raise ValueError("tol_ppm must be > 0")

    best_err = np.full(n, np.inf)
    best_j = np.zeros(n, dtype=int)
    best_z = np.zeros(n, dtype=int)
    best_ref = np.full(n, np.nan)
    best_cand = np.zeros(n, dtype=int)
    for z in range(1, charge_max + 1):
        ref = mass / z - shift
        j, e = nearest(ref, mz_cal)
        ok = np.abs(e) <= tol
        better = ok & (np.abs(e) < np.abs(best_err))
        if better.any():
            best_err[better] = e[better]
            best_j[better] = j[better]
            best_z[better] = z
            best_ref[better] = ref[j[better]]
        lo = np.searchsorted(ref, mz_cal * (1 - tol * 1e-6))
        hi = np.searchsorted(ref, mz_cal * (1 + tol * 1e-6))
        best_cand[better] = (hi - lo)[better]

    asg = best_z > 0
    out = pd.DataFrame({el: np.where(asg, library[el].to_numpy()[best_j], 0).astype(int)
                        for el in ELEMENTS})
    out["theo_mz"] = np.where(asg, best_ref, np.nan)
    out["err_ppm"] = np.where(asg, best_err, np.nan)
    out["assigned"] = asg
    out["charge"] = best_z.astype(int)
    out["n_candidates"] = np.where(asg, best_cand, 0)
    out["formula"] = [brutto_string(*t) if a else ""
                      for t, a in zip(out[list(ELEMENTS)].itertuples(index=False), asg)]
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
    if "charge" not in t.columns:
        t["charge"] = 1
    t["charge"] = t["charge"].fillna(0).astype(int)
    charge = t["charge"].to_numpy(int)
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
        z = int(charge[i]) if charge[i] >= 1 else 1
        for delta, nat, el, lab in ((C13_DELTA, C13_ABUNDANCE, "C", "13C"),
                                    (S34_DELTA, S34_ABUNDANCE, "S", "34S")):
            na = t.at[t.index[i], el]
            if na == 0:
                continue
            target = mz[i] + delta / z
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
    t.loc[lost, "charge"] = 0
    t["assigned"] = assigned
    t.loc[~assigned, "charge"] = 0
    t["charge"] = t["charge"].astype(int)
    s34 = np.full(len(t), "", dtype=object)
    has34 = set(parent[iso == "34S"])
    noise = t[noise_col].to_numpy(float)
    for i in np.where(assigned & (t["S"].to_numpy() > 0))[0]:
        exp = S34_ABUNDANCE * t["S"].iat[i] * I[i]
        s34[i] = "confirmed" if i in has34 else ("absent" if exp >= visible_sn * noise[i] else "not visible")
    t["S34_check"] = s34
    return t


def mark_duplicates(table: pd.DataFrame) -> pd.Series:
    """Один ион — один пик: дубликат по паре ``(formula, charge)``.

    Одна нейтральная формула при разных зарядах — это разные ионы и не дубликат.
    """
    a = table[table["assigned"]]
    key = ["formula", "charge"] if "charge" in a.columns else ["formula"]
    dup = a.duplicated(key, keep=False)
    out = pd.Series(False, index=table.index)
    if dup.any():
        best = a[dup].groupby(key)["intensity"].idxmax()
        out.loc[a[dup].index.difference(best.values)] = True
    return out
