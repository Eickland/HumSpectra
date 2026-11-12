"""
Загрязнения спектров природного органического вещества в отрицательном режиме ESI.
"""
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .library import brutto_string


def esi_negative_contaminants(fatty_acids=(12, 18), extra: Iterable = ()) -> Dict[str, str]:
    """
    Формулы типичных загрязнителей ESI(−): {формула: название}.

    fatty acid            CnH2nO2, n в fatty_acids (включительно); ненасыщенные (DBE 2–4) n >= 14
    LAS / oxidised LAS    линейные алкилбензолсульфонаты CnH(2n−6)O3S, C15–C22; гидрокси/кето-LAS
    alkyl sulfate         CnH(2n+2)O4S, C8–C18
    alkyl sulfonate       CnH(2n+2)O3S, C10–C18
    alkyl ethoxysulfate   C(n+2k)H(2(n+2k)+2)O(4+k)S, n 10–16, k 1–4
    docusate              C20H38O7S
    PEG, PPG              H(OC2H4)nOH, n 3–22; H(OC3H6)nOH, n 3–17

    Длинноцепочечные жирные кислоты (> C18) по умолчанию не входят: в природных водах это в основном
    компоненты растительных восков, а не лабораторные загрязнения.
    extra — дополнительные (name, C, H, O, S) или (name, C, H, O, N, S).
    """
    rows = []
    lo, hi = fatty_acids
    for n in range(lo, hi + 1):
        rows.append(("fatty acid", n, 2 * n, 2, 0, 0))
        if n >= 14:
            for dbe in (2, 3, 4):
                rows.append(("fatty acid (unsat.)", n, 2 * n + 2 - 2 * dbe, 2, 0, 0))
    for n in range(15, 23):
        rows += [("LAS", n, 2 * n - 6, 3, 0, 1), ("oxidised LAS", n, 2 * n - 6, 4, 0, 1), ("oxidised LAS", n, 2 * n - 8, 4, 0, 1)]
    for n in range(8, 19):
        rows.append(("alkyl sulfate", n, 2 * n + 2, 4, 0, 1))
    for n in range(10, 19):
        rows.append(("alkyl sulfonate", n, 2 * n + 2, 3, 0, 1))
    for n in range(10, 17):
        for k in range(1, 5):
            rows.append(("alkyl ethoxysulfate", n + 2 * k, 2 * (n + 2 * k) + 2, 4 + k, 0, 1))
    rows.append(("docusate", 20, 38, 7, 0, 1))
    for n in range(3, 23):
        rows.append(("PEG", 2 * n, 4 * n + 2, n + 1, 0, 0))
    for n in range(3, 18):
        rows.append(("PPG", 3 * n, 6 * n + 2, n + 1, 0, 0))
    for r in extra:
        rows.append(tuple(r) if len(r) == 6 else (r[0], r[1], r[2], r[3], 0, r[4]))
    return {brutto_string(c, h, o, n_, s): name for name, c, h, o, n_, s in rows}


def polyether_series(formulas: pd.DataFrame, steps=((2, 4, 1), (3, 6, 1)), min_length: int = 4,
                     dbe_max: float = 2.0, hc_min: float = 1.7) -> np.ndarray:
    """
    Полиэфироподобные ряды: формула входит в цепочку не короче min_length с шагом C2H4O или C3H6O
    (ряды Кендрика ПЭГ/ППГ) и сама насыщена (DBE <= dbe_max, H/C >= hc_min).
    Без условия на насыщенность цепочки C2H4O/C3H6O находятся почти у половины формул DOM.
    """
    keys = list(zip(formulas["C"], formulas["H"], formulas["O"], formulas["N"], formulas["S"]))
    present = set(keys)
    out = np.zeros(len(keys), bool)
    for idx, t in enumerate(keys):
        c, h, o, n, s = t
        if c == 0 or (1 + c - h / 2 + n / 2) > dbe_max or h / c < hc_min:
            continue
        for dc, dh, do in steps:
            length, a = 1, t
            while (a[0] + dc, a[1] + dh, a[2] + do, a[3], a[4]) in present:
                a = (a[0] + dc, a[1] + dh, a[2] + do, a[3], a[4]); length += 1
            a = t
            while (a[0] - dc, a[1] - dh, a[2] - do, a[3], a[4]) in present:
                a = (a[0] - dc, a[1] - dh, a[2] - do, a[3], a[4]); length += 1
            if length >= min_length:
                out[idx] = True
                break
    return out
