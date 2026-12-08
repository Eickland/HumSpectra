"""Порт ``nomspectra/diff.py`` → HumSpectra.

[NOM-SRC: diff.py:30-353] TMDS (Total Mass Difference Statistics):
``Tmds.calc``, ``Tmds.calc_by_brutto``, ``Tmds.assign``, ``assign_by_tmds``.

Kunenkov et al., Anal. Chem. 2009, 81, 10106–10115.

Стадии: ``tmds/nom_tmds_calc``, ``tmds/nom_tmds_assign``,
``tmds/nom_tmds_brutto``, ``tmds/nom_assign_by_tmds``.
"""
from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .brutto import brutto_gen
from .metadata import MetaData
from .spectrum import NomSpectrum

# [NOM-DEAD] diff.py:254-256: набор value_zero (300 000 значений) и его вливание
# в unique/counts нигде далее не используется — перенос не требуется.


def mass_diff_histogram(masses: np.ndarray, masses2: np.ndarray,
                        limit: float = 300.0, decimals: int = 3,
                        chunk: int = 1024) -> pd.DataFrame:
    """[NOM-SRC: diff.py:237-252 и 285-298] Гистограмма разностей масс.

    В оригинале — двойной цикл ``for x: for y in range(x, mass_num2)`` с нулевой
    нижней частью матрицы и последующим ``np.unique``. Здесь то же самое
    считается блоками строк (память O(chunk·n) вместо O(n²)); набор значений и
    кратности совпадают, включая нулевую строку (``counts[0] = 0``).
    """
    masses = np.asarray(masses, float)
    masses2 = np.asarray(masses2, float)
    n1, n2 = len(masses), len(masses2)
    counts: Dict[float, int] = {}
    cols = np.arange(n2)
    for i0 in range(0, n1, chunk):
        i1 = min(i0 + chunk, n1)
        block = np.abs(masses[i0:i1, None] - masses2[None, :])
        rows = np.arange(i0, i1)
        mask = (cols[None, :] >= rows[:, None]) & (block < limit)
        vals = np.round(block[mask], decimals)
        if vals.size:
            unique, cnt = np.unique(vals, return_counts=True)
            for v, c in zip(unique.tolist(), cnt.tolist()):
                counts[v] = counts.get(v, 0) + c

    unique = np.array(sorted(counts.keys()), float)
    cnt = np.array([counts[v] for v in unique.tolist()], float)
    if unique.size == 0 or unique[0] != 0.0:
        unique = np.concatenate([[0.0], unique])
        cnt = np.concatenate([[0.0], cnt])
    cnt[0] = 0.0

    out = pd.DataFrame({"mass": unique, "count": cnt})
    out["intensity"] = out["count"] / n1
    return out.sort_values("mass").reset_index(drop=True)


def assign_by_tmds(spec: "NomSpectrum",
                   tmds_spec: Optional["Tmds"] = None,
                   tmds_brutto_dict: Optional[Dict] = None,
                   rel_error: float = 3,
                   p=0.2,
                   max_num: Optional[int] = None,
                   C13_filter: bool = True) -> "NomSpectrum":
    """[NOM-SRC: diff.py:30-144 assign_by_tmds] Дописать формулы по ТMDS.

    Пик, для которого масса минус разность из TMDS попадает в уже приписанный
    пик (``rel_error`` ppm), получает формулу «разность + формула соседа».
    Разности перебираются по убыванию интенсивности: первая подходящая выигрывает.
    """
    if "assign" not in spec.table:
        raise Exception("Spectrum is not assigned")

    spec = spec.copy()

    if tmds_spec is None:
        tmds_spec = Tmds(spec=spec).calc(p=p, C13_filter=C13_filter)
        tmds_spec = tmds_spec.assign(max_num=max_num, brutto_dict=tmds_brutto_dict)
        tmds_spec = tmds_spec.calc_mass()

    tmds = tmds_spec.table.sort_values(by="intensity", ascending=False).reset_index(drop=True)
    tmds = tmds.loc[tmds["intensity"] > p].sort_values(by="mass", ascending=True).reset_index(drop=True)
    elem_tmds = tmds_spec.find_elements()

    assign_false = copy.deepcopy(spec.table.loc[spec.table["assign"] == False]).reset_index(drop=True)  # noqa: E712
    assign_true = copy.deepcopy(spec.table.loc[spec.table["assign"] == True]).reset_index(drop=True)  # noqa: E712
    masses = assign_true["mass"].values
    elem_spec = spec.find_elements()

    if len(set(elem_tmds) - set(elem_spec)) > 0:
        raise Exception(f"All elements in tmds spectrum must be in regular spectrum too. "
                        f"But {(set(elem_tmds) - set(elem_spec))} not in spectrum")
    for i in set(elem_spec) - set(elem_tmds):
        tmds[i] = 0

    mass_dif_num = len(tmds)
    min_mass = np.min(masses)

    # индексы приписанных пиков для поиска ближайшего (позиционный == label после reset_index)
    fa_mass = assign_false["mass"].to_numpy(float)
    fa_assign = assign_false["assign"].to_numpy(bool)
    fa_vals = {el: assign_false[el].to_numpy(float) for el in elem_spec}
    at_vals = {el: assign_true[el].to_numpy(float) for el in elem_spec}

    n_ref = len(masses)
    for i, row_tmds in tmds.iterrows():
        mass_shift = -row_tmds["calc_mass"]
        target = fa_mass + mass_shift
        idx0 = np.searchsorted(masses, target, side="left")
        right_ok = idx0 < n_ref
        right = np.where(right_ok, idx0, max(n_ref - 1, 0))
        left = np.maximum(idx0 - 1, 0)
        take_left = (idx0 > 0) & ((~right_ok) | (np.abs(target - masses[left]) < np.abs(target - masses[right])))
        nearest = np.where(take_left, left, np.minimum(idx0, max(n_ref - 1, 0)))
        ok = ((np.abs(masses[nearest] - target) / target * 1e6 <= rel_error)
              & (target >= min_mass) & (~fa_assign))
        for k in np.where(ok)[0]:
            fa_assign[k] = True
            for el in elem_spec:
                fa_vals[el][k] = row_tmds[el] + at_vals[el][nearest[k]]

    for el in elem_spec:
        assign_false[el] = fa_vals[el]
    assign_false["assign"] = fa_assign

    assign_true = pd.concat([assign_true, assign_false], ignore_index=True).sort_values(by="mass").reset_index(drop=True)

    out = NomSpectrum(assign_true)
    out = out.calc_mass()

    out.table = out.table[out.table["calc_mass"].isnull() |
                          ~out.table[out.table["calc_mass"].notnull()].duplicated(subset="calc_mass", keep="first")]
    spec.table = out.table.sort_values(by="mass").reset_index(drop=True)
    spec.metadata.add({"assigned_by_tmds": True})
    return spec


class Tmds(NomSpectrum):
    """[NOM-SRC: diff.py:147-349 Tmds] Спектр разностей масс.

    Kunenkov et al., Anal. Chem. 2009, 81, 10106–10115.
    """

    def __init__(self, spec: Optional["NomSpectrum"] = None,
                 table: Optional[pd.DataFrame] = None) -> None:
        if spec is None:
            self.metadata = MetaData()
            self.spec = NomSpectrum()
        else:
            self.spec = spec.copy()
            self.metadata = spec.metadata
        self.metadata["type"] = "Tmds"

        if table is None:
            self.table = pd.DataFrame()
        else:
            self.table = table

        super().__init__(self.table, self.metadata)

    def calc(self, other: Optional["NomSpectrum"] = None, p: float = 0.2,
             wide: int = 10, C13_filter: bool = True) -> "Tmds":
        """[NOM-SRC: diff.py:189-271 Tmds.calc] Разности масс и их статистика.

        ``p`` — минимальная относительная интенсивность разности; ``wide`` —
        минимальное расстояние между пиками (в шагах 0.001 Да); ``C13_filter`` —
        использовать только пики с подтверждённым ¹³C.
        """
        spec = copy.deepcopy(self.spec)
        if other is None:
            spec2 = copy.deepcopy(self.spec)
        else:
            spec2 = copy.deepcopy(other)

        if C13_filter:
            spec = spec.filter_by_C13(remove=True)
            spec2 = spec2.filter_by_C13(remove=True)
        else:
            spec = spec.drop_unassigned()
            spec2 = spec2.drop_unassigned()

        masses = spec.table["mass"].values
        masses2 = spec2.table["mass"].values

        mass_num = len(masses)
        mass_num2 = len(masses2)

        if mass_num < 2 or mass_num2 < 2:
            raise Exception("Too low number of assigned peaks")

        tmds_spec = mass_diff_histogram(masses, masses2, limit=300.0)

        peaks, properties = find_peaks(tmds_spec["intensity"], distance=wide, prominence=p / 2)
        prob = []
        for peak in peaks:
            prob.append(tmds_spec.loc[peak - 5:peak + 5, "intensity"].sum())
        tmds_spec = tmds_spec.loc[peaks].reset_index(drop=True)
        tmds_spec["intensity"] = prob
        tmds_spec = tmds_spec.loc[tmds_spec["intensity"] > p]

        self.table = tmds_spec
        return self

    def calc_by_brutto(self) -> "Tmds":
        """[NOM-SRC: diff.py:273-302 Tmds.calc_by_brutto] Разности по расчётным массам формул."""
        mass = self.spec.drop_unassigned().calc_error().table["calc_mass"].values
        massl = len(mass)
        self.table = mass_diff_histogram(mass, mass, limit=np.inf, decimals=6)
        self.table = self.table.sort_values(by="mass").reset_index(drop=True)
        return self

    def assign(self, generated_bruttos_table: Optional[pd.DataFrame] = None,
               error: float = 0.001, brutto_dict: Optional[dict] = None,
               max_num: Optional[int] = None) -> "Tmds":
        """[NOM-SRC: diff.py:304-349 Tmds.assign] Формула разности по массе (абс. ошибка).

        По умолчанию диапазоны ``C(-1,20), H(-4,40), O(-1,20), N(-1,2)`` без
        правил; ``max_num`` — оставить самых интенсивных (в оригинале ``loc[:max_num]``,
        то есть ``max_num + 1`` строк — поведение сохранено).
        """
        if brutto_dict is None:
            brutto_dict = {"C": (-1, 20), "H": (-4, 40), "O": (-1, 20), "N": (-1, 2)}

        if generated_bruttos_table is None:
            generated_bruttos_table = brutto_gen(brutto_dict, rules=False)
            generated_bruttos_table = generated_bruttos_table.loc[generated_bruttos_table["mass"] > 0]

        res = super().assign(generated_bruttos_table=generated_bruttos_table, abs_error=error,
                             sign="0").drop_unassigned().table

        if max_num is not None and len(res) > max_num:
            res = res.sort_values(by="intensity", ascending=False).reset_index(drop=True)
            res = res.loc[:max_num].reset_index(drop=True)
            res = res.sort_values(by="mass").reset_index(drop=True)

        self.table = res
        return self
