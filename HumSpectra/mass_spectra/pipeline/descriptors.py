"""
Дескрипторы формул и проб. Определения совпадают с mass_descriptors (dbe, dbe_o, dbe_oc, ai, nosc, cram,
mol_class(how='laszakovits'), get_squares_vk(square_indices='standard')), но вычисляются векторно;
добавлен AI_mod (Koch & Dittmar 2006, с 0.5·O).
AI и AI_mod по Koch & Dittmar: при DBE_AI <= 0 или CAI <= 0 индекс равен 0 (md.ai в этом случае возвращает
отношение как есть, в том числе положительное при обоих отрицательных).
"""
from typing import Dict

import numpy as np
import pandas as pd

LASZAKOVITS = (("lignin", .86, 1.34, .21, .44), ("tannin", .7, 1.01, .16, .84), ("peptide", 1.33, 1.84, .17, .48),
               ("lipid", 1.34, 2.18, .01, .35), ("carbohydrate", 1.53, 2.2, .56, 1.23), ("aminosugar", 1.62, 2.35, .56, .95))
HC_BINS = ((1.8, 2.2), (1.4, 1.8), (1, 1.4), (0.6, 1), (0, 0.6))
OC_BINS = ((0, .25), (.25, .5), (.5, .75), (.75, 1))
STANDARD_SQUARES = {(0, 0): 5, (0, 1): 10, (0, 2): 15, (0, 3): 20, (1, 0): 4, (1, 1): 9, (1, 2): 14, (1, 3): 19,
                    (2, 0): 3, (2, 1): 8, (2, 2): 13, (2, 3): 18, (3, 0): 2, (3, 1): 7, (3, 2): 12, (3, 3): 17,
                    (4, 0): 1, (4, 1): 6, (4, 2): 11, (4, 3): 16}
METRICS = ("mz", "C", "H", "O", "N", "S", "H/C", "O/C", "DBE", "DBE-O", "DBE-OC", "AI", "AI_mod", "NOSC")


def formula_metrics(F: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет к таблице формул (колонки C, H, O, N, S) H/C, O/C, DBE, DBE-O, DBE-OC, AI, AI_mod, NOSC, CRAM,
    class_laszakovits, elemental_class (CHO/CHON/CHOS/CHONS) и square (D01–D20, стандартная нумерация get_squares_vk).
    """
    F = F.copy()
    C, H, O, N, S = (F[c].astype(float) for c in "CHONS")
    F["H/C"], F["O/C"] = H / C, O / C
    F["DBE"] = 1 + C - 0.5 * (H - N)
    F["DBE-O"] = F["DBE"] - O
    F["DBE-OC"] = (F["DBE"] - O) / C
    dbe_ai, cai = 1 + C - O - S - 0.5 * (H + N), C - O - N - S
    F["AI"] = np.where(cai > 0, np.clip(dbe_ai / np.where(cai > 0, cai, 1), 0, None), 0.0)
    dbe_m, cai_m = 1 + C - 0.5 * O - S - 0.5 * (H + N), C - 0.5 * O - N - S
    F["AI_mod"] = np.where(cai_m > 0, np.clip(dbe_m / np.where(cai_m > 0, cai_m, 1), 0, None), 0.0)
    F["NOSC"] = 4 - (4 * C + H - 2 * O - 3 * N - 2 * S) / C
    d, Oz = F["DBE"], O.replace(0, np.nan)
    F["CRAM"] = ((d / C >= .3) & (d / C <= .68) & (d / H >= .2) & (d / H <= .95) & (O > 0)
                 & (d / Oz >= .77) & (d / Oz <= 1.75)).fillna(False).astype(bool)
    cls = np.full(len(F), "undefinded", dtype=object)
    free = np.ones(len(F), bool)
    for name, a, b, c, e in LASZAKOVITS:
        m = free & (F["H/C"] >= a).to_numpy() & (F["H/C"] <= b).to_numpy() & (F["O/C"] >= c).to_numpy() & (F["O/C"] <= e).to_numpy()
        cls[m] = name
        free &= ~m
    F["class_laszakovits"] = cls
    F["elemental_class"] = np.where(S > 0, np.where(N > 0, "CHONS", "CHOS"), np.where(N > 0, "CHON", "CHO"))
    sq = np.zeros(len(F), int)
    for r, (h0, h1) in enumerate(HC_BINS):
        for c, (o0, o1) in enumerate(OC_BINS):
            m = ((F["O/C"] >= o0) & (F["O/C"] < o1) & (F["H/C"] >= h0) & (F["H/C"] < h1)).to_numpy()
            sq[m] = STANDARD_SQUARES[(r, c)]
    F["square"] = [f"D{v:02d}" if v else "" for v in sq]
    return F


def sample_descriptors(F: pd.DataFrame) -> Dict[str, float]:
    """
    Дескрипторы пробы по таблице formula_metrics: доли по числу формул (классы, CRAM, классы Ласаковича, D01–D20),
    средние без весов (mean_*) и взвешенные по интенсивности (wmean_*).
    """
    out = {"n_formulas": int(len(F))}
    if len(F) == 0:
        return out
    w = F["intensity"] / F["intensity"].sum() if "intensity" in F else pd.Series(1 / len(F), index=F.index)
    for k in ("CHO", "CHON", "CHOS", "CHONS"):
        out[k] = float((F["elemental_class"] == k).mean())
    out["CRAM"] = float(F["CRAM"].mean())
    for name, *_ in LASZAKOVITS:
        out[f"lasz_{name}"] = float((F["class_laszakovits"] == name).mean())
    out["lasz_undefinded"] = float((F["class_laszakovits"] == "undefinded").mean())
    for i in range(1, 21):
        out[f"D{i:02d}"] = float((F["square"] == f"D{i:02d}").mean())
    for k in METRICS:
        col = "theo_mz" if k == "mz" and "theo_mz" in F else k
        if col in F:
            out[f"mean_{k}"] = float(F[col].mean())
            out[f"wmean_{k}"] = float(np.sum(w * F[col]))
    return out
