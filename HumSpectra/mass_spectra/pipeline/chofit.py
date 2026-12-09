"""Fused assign.chofit: генерация CHONS-кандидатов по массе и выбор ближайшего.

Это CHOFIT-подобный mass-balance вариант: гетероатомы N/S перебираются, C/O —
сетка, H восстанавливается из точной массы. Это не LMM-ядро CHOFIT[n-3],
но fused-стадия с тем же контрактом assign и без глобальной библиотеки.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .library import ELECTRON, PROTON_H, brutto_string
from .stages.params import ChofitParams

_M = {"C": 12.0, "H": 1.00782503223, "O": 15.99491461957,
      "N": 14.00307400443, "S": 31.9720711744}
_SHIFT = PROTON_H - ELECTRON


def _candidates_for_mass(target: float, p: ChofitParams) -> pd.DataFrame:
    """Все CHONS-формулы в пределах tol_ppm для нейтральной массы target."""
    c = np.arange(p.c_min, p.c_max + 1, dtype=float)
    o = np.arange(p.o_min, p.o_max + 1, dtype=float)
    C, O = np.meshgrid(c, o, indexing="ij")
    rows = []
    tol = abs(target) * p.tol_ppm * 1e-6
    for n in range(0, p.n_max + 1):
        for s in range(0, p.s_max + 1):
            rem = target - n * _M["N"] - s * _M["S"]
            H = (rem - C * _M["C"] - O * _M["O"]) / _M["H"]
            Hr = np.rint(H)
            mask = (Hr >= p.h_min) & (Hr <= p.h_max) & (C >= 1)
            if not mask.any():
                continue
            Cm, Om, Hm = C[mask], O[mask], Hr[mask]
            mass = Cm * _M["C"] + Hm * _M["H"] + Om * _M["O"] + n * _M["N"] + s * _M["S"]
            err = mass - target
            ok = np.abs(err) <= tol
            if not ok.any():
                continue
            Cm, Om, Hm, mass, err = Cm[ok], Om[ok], Hm[ok], mass[ok], err[ok]
            hc = Hm / Cm
            oc = Om / Cm
            dbeo = 1.0 + Cm - 0.5 * Hm + 0.5 * n - Om
            valid = (hc > 0.25) & (hc < 2.2) & (oc < 1.0) & (dbeo <= 10)
            if n:
                valid &= ((Hm + n) % 2) == 0
            for cc, hh, oo, mm, ee in zip(Cm[valid], Hm[valid], Om[valid],
                                          mass[valid], err[valid]):
                rows.append((int(cc), int(hh), int(oo), n, s, float(mm),
                             float(ee / target * 1e6)))
    if not rows:
        return pd.DataFrame(columns=["C", "H", "O", "N", "S", "mass", "err_ppm"])
    return pd.DataFrame(rows, columns=["C", "H", "O", "N", "S", "mass", "err_ppm"])


def assign_chofit(mz_cal: np.ndarray, p: ChofitParams) -> pd.DataFrame:
    mz = np.asarray(mz_cal, float)
    out = pd.DataFrame({
        "C": np.zeros(len(mz), int), "H": np.zeros(len(mz), int),
        "O": np.zeros(len(mz), int), "N": np.zeros(len(mz), int),
        "S": np.zeros(len(mz), int), "theo_mz": np.full(len(mz), np.nan),
        "err_ppm": np.full(len(mz), np.nan), "assigned": np.zeros(len(mz), bool),
        "charge": np.zeros(len(mz), int), "n_candidates": np.zeros(len(mz), int),
        "formula": np.full(len(mz), "", dtype=object),
    })
    for i, m in enumerate(mz):
        best = None
        n_cand = 0
        for z in range(1, p.charge_max + 1):
            target = (m + _SHIFT) * z
            cand = _candidates_for_mass(float(target), p)
            if cand.empty:
                continue
            cand = cand.assign(theo_mz=cand["mass"] / z - _SHIFT)
            cand["mz_err"] = (m - cand["theo_mz"]) / cand["theo_mz"] * 1e6
            cand = cand[np.abs(cand["mz_err"]) <= p.tol_ppm]
            n_cand += len(cand)
            if cand.empty:
                continue
            k = cand["mz_err"].abs().idxmin()
            row = cand.loc[k]
            if best is None or abs(row["mz_err"]) < abs(best[1]["mz_err"]):
                best = (z, row, cand)
        if best is None:
            continue
        z, row, _ = best
        out.loc[i, ["C", "H", "O", "N", "S"]] = [int(row[c]) for c in ("C", "H", "O", "N", "S")]
        out.loc[i, "theo_mz"] = float(row["theo_mz"])
        out.loc[i, "err_ppm"] = float(row["mz_err"])
        out.loc[i, "assigned"] = True
        out.loc[i, "charge"] = z
        out.loc[i, "n_candidates"] = n_cand
        out.loc[i, "formula"] = brutto_string(int(row["C"]), int(row["H"]),
                                              int(row["O"]), int(row["N"]), int(row["S"]))
    return out


class ChofitRunner:
    def run(self, ctx, params: ChofitParams) -> object:
        from .core.data import StepResult
        peaks = ctx.require("peaks")
        mz = peaks["mz_cal"].to_numpy(float) if "mz_cal" in peaks else peaks["mz"].to_numpy(float)
        A = assign_chofit(mz, params)
        table = pd.concat([peaks.reset_index(drop=True), A], axis=1)
        ctx.table = table
        ctx.meta.update(assign_tol_ppm=params.tol_ppm,
                        assign_tol_min=params.tol_ppm,
                        assign_tol_max=params.tol_ppm)
        return StepResult(output=table, metrics={
            "n_assigned": int(A["assigned"].sum()),
            "n_candidates": int(A["n_candidates"].sum()),
            "method": "chofit_mass_balance",
        })
