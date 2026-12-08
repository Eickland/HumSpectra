"""Порт ``nomspectra/spectrum.py`` → HumSpectra.

[NOM-SRC: spectrum.py:36-1813 ``Spectrum``] Класс ``NomSpectrum`` повторяет
табличную модель NOMspectra: ``table`` (mass, intensity, brutto, calc_mass,
rel_error, ...) + ``metadata`` (MetaData) и цепочки методов, возвращающих
копию (декоратор ``@_copy`` как в оригинале).

Стадии HumSpectra, которые вызывают эти методы, помечены ``[NOM-STAGE: ...]``
в ``pipeline/stages/nom_runners.py``. Карта переноса:
``docs/nomspectra_port_2026-12-07.md``.
"""
from __future__ import annotations

import copy
import json
import os
from functools import wraps
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import spatial
from scipy.optimize import curve_fit

from .brutto import brutto_gen, elements_table, gen_from_brutto, get_elements_masses
from .metadata import MetaData
from ..tables import ensure_mass_intensity, read_peak_table

# Константы NOMspectra [NOM-SRC: spectrum.py:339,552,737-741]
ELECTRON = 0.00054858
PROTON_H = 1.007825
C13_DELTA = 1.003355          # C13 - C12
MASS_SHIFT_NEG = -ELECTRON + PROTON_H
MASS_SHIFT_POS = ELECTRON


def _copy(func):
    """[NOM-SRC: spectrum.py:403-423 Spectrum._copy] Копия self и Spectrum-аргументов."""
    @wraps(func)
    def wrapped(self, *args, **kwargs):
        self = copy.deepcopy(self)
        args = tuple(copy.deepcopy(a) if isinstance(a, NomSpectrum) else a for a in args)
        kwargs = {k: copy.deepcopy(v) if isinstance(v, NomSpectrum) else v for k, v in kwargs.items()}
        return func(self, *args, **kwargs)
    return wrapped


class NomSpectrum(object):
    """[NOM-SRC: spectrum.py:36-61 Spectrum] Масс-спектр как таблица + метаданные."""

    def __init__(self, table: Optional[pd.DataFrame] = None,
                 metadata: Optional[Dict] = None) -> None:
        if table is not None:
            self.table = table
        else:
            self.table = pd.DataFrame(columns=["mass", "intensity", "brutto", "calc_mass", "rel_error"])
        self.metadata = MetaData(metadata)

    # ---------------------------------------------------------------- IO

    @staticmethod
    def _from_table_frame(table: pd.DataFrame,
                          filename: Union[Path, str],
                          mapper: Optional[Mapping[str, str]] = None,
                          ignore_columns: Optional[Sequence[str]] = None,
                          take_columns: Optional[Sequence[str]] = None,
                          take_only_mz: bool = False,
                          intens_min: Optional[Union[int, float]] = None,
                          intens_max: Optional[Union[int, float]] = None,
                          mass_min: Optional[Union[int, float]] = None,
                          mass_max: Optional[Union[int, float]] = None,
                          assign_mark: bool = False,
                          metadata: Optional[Dict] = None) -> "NomSpectrum":
        """[NOM-EXT] Общая постобработка прочитанной таблицы (read_csv/read_table)."""
        if mapper:
            table = table.rename(columns=mapper)
        if take_columns:
            table = table.loc[:, take_columns]
        if ignore_columns:
            table = table.drop(columns=ignore_columns)
        if take_only_mz:
            table = table.loc[:, ["mass", "intensity"]]
        if intens_min is not None:
            table = table.loc[table["intensity"] > intens_min]
        if intens_max is not None:
            table = table.loc[table["intensity"] < intens_max]
        if mass_min is not None:
            table = table.loc[table["mass"] > mass_min]
        if mass_max is not None:
            table = table.loc[table["mass"] < mass_max]

        table = table.sort_values(by="mass").reset_index(drop=True)

        if metadata is None:
            metadata = {}
        if "name" not in metadata:
            head, tail = os.path.split(str(filename))
            metadata["name"] = tail.split(".")[0]

        res = NomSpectrum(table=table, metadata=metadata)
        if assign_mark:
            res._mark_assigned_by_brutto()
        return res

    @staticmethod
    def read_csv(filename: Union[Path, str],
                 mapper: Optional[Mapping[str, str]] = None,
                 ignore_columns: Optional[Sequence[str]] = None,
                 take_columns: Optional[Sequence[str]] = None,
                 take_only_mz: bool = False,
                 sep: str = ",",
                 intens_min: Optional[Union[int, float]] = None,
                 intens_max: Optional[Union[int, float]] = None,
                 mass_min: Optional[Union[int, float]] = None,
                 mass_max: Optional[Union[int, float]] = None,
                 assign_mark: bool = False,
                 metadata: Optional[Dict] = None) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:63-166 Spectrum.read_csv] Чтение таблицы пиков."""
        table = pd.read_csv(filename, sep=sep)
        return NomSpectrum._from_table_frame(
            table, filename, mapper=mapper, ignore_columns=ignore_columns,
            take_columns=take_columns, take_only_mz=take_only_mz,
            intens_min=intens_min, intens_max=intens_max, mass_min=mass_min,
            mass_max=mass_max, assign_mark=assign_mark, metadata=metadata)

    @staticmethod
    def read_table(filename: Union[Path, str],
                   sep: Optional[str] = None,
                   sheet: Union[int, str] = 0,
                   engine: Optional[str] = None,
                   auto_mapper: bool = True,
                   mapper: Optional[Mapping[str, str]] = None,
                   ignore_columns: Optional[Sequence[str]] = None,
                   take_columns: Optional[Sequence[str]] = None,
                   take_only_mz: bool = False,
                   intens_min: Optional[Union[int, float]] = None,
                   intens_max: Optional[Union[int, float]] = None,
                   mass_min: Optional[Union[int, float]] = None,
                   mass_max: Optional[Union[int, float]] = None,
                   assign_mark: bool = False,
                   metadata: Optional[Dict] = None) -> "NomSpectrum":
        """[NOM-EXT] CSV/TXT/TSV/XLSX/XLS → ``NomSpectrum``.

        Расширение платформы: тот же результат, что ``read_csv``, но формат и
        разделитель определяются по файлу, колонки ``m/z``/``I``/… приводятся к
        ``mass``/``intensity`` (``auto_mapper``). ``mapper`` вызывающего кода
        применяется после автоопределения и имеет приоритет.
        """
        table = read_peak_table(filename, sep=sep, sheet=sheet, engine=engine,
                                auto_mapper=auto_mapper)
        table = ensure_mass_intensity(table, filename)
        return NomSpectrum._from_table_frame(
            table, filename, mapper=mapper, ignore_columns=ignore_columns,
            take_columns=take_columns, take_only_mz=take_only_mz,
            intens_min=intens_min, intens_max=intens_max, mass_min=mass_min,
            mass_max=mass_max, assign_mark=assign_mark, metadata=metadata)

    def to_csv(self, filename: Union[Path, str], sep: str = ",") -> None:
        """[NOM-SRC: spectrum.py:168-186 Spectrum.to_csv]"""
        self.table.to_csv(filename, sep=sep, index=False)

    @staticmethod
    def read_json(filename: Union[Path, str]) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:188-208 Spectrum.read_json]"""
        with open(filename, "rb") as data:
            res = json.load(data)[0]
        table = pd.DataFrame(res["table"])
        metadata = res["metadata"]
        return NomSpectrum(table=table, metadata=metadata)

    def to_json(self, filename: Union[Path, str]) -> None:
        """[NOM-SRC: spectrum.py:210-223 Spectrum.to_json]"""
        out = {"metadata": copy.deepcopy(dict(self.metadata))}
        out["table"] = self.table.to_dict()
        with open(filename, "w") as f:
            json.dump([out], f)

    # ------------------------------------------------------- element helpers

    def find_elements(self) -> Optional[Sequence[str]]:
        """[NOM-SRC: spectrum.py:225-251 Spectrum.find_elements] Элементы из колонок."""
        main_elems = elements_table()["element"].values
        all_elems = elements_table()["element_isotop"].values

        elems = []
        for col in self.table.columns:
            if col in main_elems:
                elems.append(col)
            elif col in all_elems:
                elems.append(col)

        if len(elems) == 0:
            elems = None

        self.metadata.add({"elems": elems})
        return elems

    def _mark_assigned_by_brutto(self) -> None:
        """[NOM-SRC: spectrum.py:253-270 Spectrum._mark_assigned_by_brutto]"""
        assign = []
        elems = self.find_elements()
        for i, row in self.table.iterrows():
            flag = False
            for el in elems:
                if row[el] > 0:
                    flag = True
            assign.append(flag)
        self.table["assign"] = assign

    # ------------------------------------------------------------- assign

    @_copy
    def assign(self,
               brutto_dict: Optional[dict] = None,
               generated_bruttos_table: Optional[pd.DataFrame] = None,
               rel_error: Optional[float] = None,
               abs_error: Optional[float] = None,
               sign: str = "-",
               mass_min: Optional[float] = None,
               mass_max: Optional[float] = None,
               intensity_min: Optional[float] = None,
               intensity_max: Optional[float] = None,
               charge_max: int = 1) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:272-401 Spectrum.assign] Брутто-формула на пик.

        Ионная поправка: ``-`` → ``+1.00727642`` Да, ``+`` → ``+0.00054858``,
        ``0`` → 0. Поиск ближайшей массы библиотеки; допуск ``rel_error/charge``
        ppm либо ``abs_error/charge`` Да; при равенстве — меньшая масса.
        """
        if generated_bruttos_table is None:
            generated_bruttos_table = brutto_gen(brutto_dict)

        if mass_min is None:
            mass_min = self.table["mass"].min()
        if mass_max is None:
            mass_max = self.table["mass"].max()
        if intensity_min is None:
            intensity_min = self.table["intensity"].min()
        if intensity_max is None:
            intensity_max = self.table["intensity"].max()

        if sign == "-":
            mass_shift = -ELECTRON + PROTON_H
        elif sign == "+":
            mass_shift = ELECTRON
        elif sign == "0":
            mass_shift = 0
        else:
            raise Exception('Sended sign to assign method is not correct. May be "+","-","0"')

        self.metadata.add({"sign": sign})

        if rel_error is not None:
            rel = True
        if abs_error is not None:
            rel = False
        if rel_error is not None and abs_error is not None:
            raise Exception("one of rel_error or abs_error must be None in assign method")
        if rel_error is None and abs_error is None:
            rel = True
            rel_error = 0.5

        self.table = self.table.loc[:, ["mass", "intensity"]].reset_index(drop=True)
        table = self.table.copy()

        masses = generated_bruttos_table["mass"].values

        elems = list(generated_bruttos_table.drop(columns=["mass"]))
        bruttos = generated_bruttos_table[elems].values.tolist()

        res = []
        for index, row in table.iterrows():
            if (row["mass"] < mass_min or
                    row["mass"] > mass_max or
                    row["intensity"] < intensity_min or
                    row["intensity"] > intensity_max):
                res.append({"assign": False})
                continue

            for charge in range(1, charge_max + 1):
                mass = (row["mass"] + mass_shift) * charge
                idx = np.searchsorted(masses, mass, side="left")
                if idx > 0 and (idx == len(masses) or
                                np.fabs(mass - masses[idx - 1]) < np.fabs(mass - masses[idx])):
                    idx -= 1

                if rel:
                    if np.fabs(masses[idx] - mass) / mass * 1e6 <= rel_error / charge:
                        res.append({**dict(zip(elems, bruttos[idx])), "assign": True, "charge": charge})
                        break
                else:
                    if np.fabs(masses[idx] - mass) <= abs_error / charge:
                        res.append({**dict(zip(elems, bruttos[idx])), "assign": True, "charge": charge})
                        break
            else:
                res.append({"assign": False, "charge": 1})

        res = pd.DataFrame(res)

        table = table.join(res)
        self.table = self.table.merge(table, how="outer", on=list(self.table.columns))
        self.table["assign"] = self.table["assign"].fillna(False)
        self.table["charge"] = self.table["charge"].fillna(1)

        return self

    # ---------------------------------------------------------- filtering

    @_copy
    def noise_filter(self,
                     force: float = 1.5,
                     intensity: Optional[float] = None,
                     quantile: Optional[float] = None) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:425-484 Spectrum.noise_filter] Отсечение шума.

        ``intensity`` — порог по абсолютной интенсивности; ``quantile`` — по
        квантилю; иначе авто-порог по точке максимального спада числа пиков
        (``np.gradient``), умноженной на ``force``.
        """
        if intensity is not None:
            self.table = self.table.loc[self.table["intensity"] > intensity].reset_index(drop=True)
            self.metadata.add({"noise filter": f"intensity {intensity}"})
        elif quantile is not None:
            tresh = self.table["intensity"].quantile(quantile)
            self.table = self.table.loc[self.table["intensity"] > tresh].reset_index(drop=True)
            self.metadata.add({"noise filter": f"quantile {quantile}"})
        else:
            intens = self.table["intensity"].values
            cut_diapasone = np.linspace(0, np.mean(intens), 100)

            d = []
            for i in cut_diapasone:
                d.append(len(intens[intens > i]))

            dx = np.gradient(d, 1)
            tresh = np.where(dx == np.min(dx))
            cut = cut_diapasone[tresh[0][0]] * force
            self.table = self.table.loc[self.table["intensity"] > cut].reset_index(drop=True)
            self.metadata.add({"noise filter": f"force {force}"})

        return self

    @_copy
    def drop_unassigned(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:486-506 Spectrum.drop_unassigned]"""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")
        self.table = self.table.loc[self.table["assign"] == True].reset_index(drop=True)  # noqa: E712
        self.metadata.add({"drop_unassigned": True})
        return self

    @_copy
    def merge_duplicates(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:508-522 Spectrum.merge_duplicates] Слияние по calc_mass."""
        if "calc_mass" not in self.table.columns:
            self = self.calc_mass()
        cols = {col: ("sum" if col == "intensity" else "max") for col in self.table.columns}
        self.table = self.table.groupby(["calc_mass"], as_index=False).agg(cols)
        return self

    @_copy
    def filter_by_C13(self, rel_error: float = 0.5, remove: bool = False) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:524-573 Spectrum.filter_by_C13] Поиск пика +1.003355 Да."""
        self.table = self.table.sort_values(by="mass").reset_index(drop=True)

        flags = np.zeros(self.table.shape[0], dtype=bool)
        masses = self.table["mass"].values

        for index in range(len(masses)):
            mass = masses[index] + C13_DELTA
            error = mass * rel_error * 0.000001
            idx = np.searchsorted(masses, mass, side="left")
            if idx > 0 and (idx == len(masses) or
                            np.fabs(mass - masses[idx - 1]) < np.fabs(mass - masses[idx])):
                idx -= 1
            if np.fabs(masses[idx] - mass) <= error:
                flags[index] = True

        self.table["C13_peak"] = flags

        if remove:
            self.table = self.table.loc[(self.table["C13_peak"] == True) &  # noqa: E712
                                        (self.table["assign"] == True)].reset_index(drop=True)  # noqa: E712
            self.metadata.add({"filter_C13": True})

        return self

    @_copy
    def normalize(self, how: str = "sum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:575-606 Spectrum.normalize] Нормировка интенсивности."""
        if how == "max":
            self.table["intensity"] /= self.table["intensity"].max()
        elif how == "sum":
            self.table["intensity"] /= self.table["intensity"].sum()
        elif how == "median":
            self.table["intensity"] /= self.table["intensity"].median()
        elif how == "mean":
            self.table["intensity"] /= self.table["intensity"].mean()
        else:
            raise Exception(f"There is no such mode: {how}")
        self.metadata.add({"normilize": how})
        return self

    @_copy
    def merge_isotopes(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:608-635 Spectrum.merge_isotopes] ``C_13`` → ``C``."""
        elems = self.find_elements()
        for el in elems:
            res = el.split("_")
            if len(res) == 2:
                if res[0] not in self.table:
                    self.table[res[0]] = 0
                self.table[res[0]] = self.table[res[0]] + self.table[el]
                self.table = self.table.drop(columns=[el])
        self.metadata.add({"merge_isotopes": True})
        return self

    def copy(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:637-649 Spectrum.copy] Глубокая копия."""
        table = copy.deepcopy(self.table)
        metadata = copy.deepcopy(self.metadata)
        return NomSpectrum(table=table, metadata=metadata)

    # ------------------------------------------------------------- masses

    @_copy
    def calc_mass(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:651-676 Spectrum.calc_mass] ``calc_mass`` из формулы."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        elems = self.find_elements()
        table = self.table.loc[:, elems].copy()
        masses = get_elements_masses(elems)

        self.table["calc_mass"] = table.multiply(masses).sum(axis=1)
        self.table["calc_mass"] = np.round(self.table["calc_mass"], 6)
        self.table.loc[self.table["calc_mass"] == 0, "calc_mass"] = np.nan
        return self

    @_copy
    def _calc_sign(self) -> str:
        """[NOM-SRC: spectrum.py:678-701 Spectrum._calc_sign] Режим ионизации по ошибке."""
        self = self.drop_unassigned()
        value = (self.table["calc_mass"] / self.table["charge"] - self.table["mass"]).mean()
        value = np.round(value, 4)
        if value > 1:
            return "-"
        elif 0.0004 < value < 0.01:
            return "+"
        else:
            return "0"

    @_copy
    def calc_error(self, sign: Optional[str] = None) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:703-747 Spectrum.calc_error] ``abs_error`` и ``rel_error``."""
        if "calc_mass" not in self.table:
            self = self.calc_mass()

        if "charge" not in self.table.columns:
            self.table["charge"] = 1

        if sign is None:
            if "sign" in self.metadata:
                sign = self.metadata["sign"]
            else:
                sign = self._calc_sign()

        if sign == "-":
            self.table["abs_error"] = ((self.table["mass"] + MASS_SHIFT_NEG) * self.table["charge"]) - self.table["calc_mass"]
        elif sign == "+":
            self.table["abs_error"] = ((self.table["mass"] + MASS_SHIFT_POS) * self.table["charge"]) - self.table["calc_mass"]
        elif sign == "0":
            self.table["abs_error"] = (self.table["mass"] * self.table["charge"]) - self.table["calc_mass"]
        else:
            raise ValueError('Sended sign or sign in metadata is not correct. May be "+","-","0"')

        self.table["rel_error"] = self.table["abs_error"] / self.table["mass"] * 1e6
        return self

    # ------------------------------------------------ операции с двумя спектрами

    @_copy
    def __or__(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:753-785 Spectrum.__or__] Объединение по calc_mass."""
        self = self.normalize()
        other = other.normalize()

        if "calc_mass" not in self.table:
            self = self.calc_mass()
        if "calc_mass" not in other.table:
            other = other.calc_mass()

        a = self.table.dropna()
        b = other.table.dropna()

        merged_df = pd.merge(a, b, on="calc_mass", how="outer", sort=True)
        merged_df["intensity"] = merged_df[["intensity_x", "intensity_y"]].mean(axis=1)
        merged_df = merged_df.drop(["intensity_x", "intensity_y"], axis=1)
        for col in merged_df.columns:
            if col[-2:] == "_x":
                merged_df[col[:-2]] = np.where(
                    merged_df[f"{col[:-2]}_x"].isnull(), merged_df[f"{col[:-2]}_y"],
                    np.where(merged_df[f"{col[:-2]}_y"].isnull(), merged_df[f"{col[:-2]}_x"],
                             merged_df[f"{col[:-2]}_x"]))
                merged_df = merged_df.drop([col, f"{col[:-2]}_y"], axis=1)

        metadata = {"operate": "or", "name": MetaData.combine_two_name(self, other)}
        return NomSpectrum(table=merged_df, metadata=metadata)

    @_copy
    def __xor__(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:787-805 Spectrum.__xor__] Симметричная разность."""
        sub1 = self.__sub__(other)
        sub2 = other.__sub__(self)
        a = sub1.__or__(sub2)
        metadata = {"operate": "xor", "name": MetaData.combine_two_name(self, other)}
        a.metadata = MetaData(metadata)
        return a

    @_copy
    def __and__(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:807-839 Spectrum.__and__] Пересечение по calc_mass."""
        self = self.normalize()
        other = other.normalize()

        if "calc_mass" not in self.table:
            self = self.calc_mass()
        if "calc_mass" not in other.table:
            other = other.calc_mass()

        a = self.table.dropna()
        b = other.table.dropna()

        merged_df = pd.merge(a, b, on="calc_mass", how="inner", sort=True)
        merged_df["intensity"] = merged_df[["intensity_x", "intensity_y"]].mean(axis=1)
        merged_df = merged_df.drop(["intensity_x", "intensity_y"], axis=1)
        for col in merged_df.columns:
            if col[-2:] == "_x":
                merged_df[col[:-2]] = np.where(
                    merged_df[f"{col[:-2]}_x"].isnull(), merged_df[f"{col[:-2]}_y"],
                    np.where(merged_df[f"{col[:-2]}_y"].isnull(), merged_df[f"{col[:-2]}_x"],
                             merged_df[f"{col[:-2]}_x"]))
                merged_df = merged_df.drop([col, f"{col[:-2]}_y"], axis=1)

        metadata = {"operate": "and", "name": MetaData.combine_two_name(self, other)}
        return NomSpectrum(table=merged_df, metadata=metadata)

    def __add__(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:841-850 Spectrum.__add__]"""
        return self.__or__(other)

    @_copy
    def __sub__(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:852-887 Spectrum.__sub__] Только уникальные формулы self."""
        self = self.normalize()
        other = other.normalize()

        if "calc_mass" not in self.table:
            self = self.calc_mass()
        if "calc_mass" not in other.table:
            other = other.calc_mass()

        a = self.table["calc_mass"].dropna().to_list()
        b = other.table["calc_mass"].dropna().to_list()
        operate = set(a) - set(b)

        mark = []
        res = copy.deepcopy(self.table)
        for i, row in res.iterrows():
            if row["calc_mass"] in operate:
                mark.append(row["calc_mass"])
            else:
                mark.append(np.nan)
        res["calc_mass"] = mark
        res = res.dropna()

        metadata = {"operate": "sub", "name": MetaData.combine_two_name(self, other)}
        return NomSpectrum(table=res, metadata=metadata)

    @_copy
    def intens_sub(self, other: "NomSpectrum") -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:889-936 Spectrum.intens_sub] Вычитание по интенсивности."""
        self = self.normalize()
        other = other.normalize()

        if "calc_mass" not in self.table:
            self = self.calc_mass()
        if "calc_mass" not in other.table:
            other = other.calc_mass()

        m = self & other
        msc = m.table["calc_mass"].values

        massE = self.table["calc_mass"].values
        rE = self.table[np.isin(massE, msc)]
        massL = other.table["calc_mass"].values
        rL = other.table[np.isin(massL, msc)]

        rE = rE.copy()
        rE["intensity"] = rE["intensity"] - rL["intensity"]
        rE = rE.loc[rE["intensity"] > 0]

        res = (self - other) + NomSpectrum(rE)
        metadata = {"operate": "intens_sub", "name": MetaData.combine_two_name(self, other)}
        res.metadata = MetaData(metadata)
        return res

    @_copy
    def simmilarity(self, other: "NomSpectrum", mode: Union[str, Callable] = "cosine",
                    func=None) -> float:
        """[NOM-SRC: spectrum.py:938-998 Spectrum.simmilarity] Сходство спектров.

        ``mode``: ``cosine`` (по умолчанию), ``tanimoto``, ``jaccard`` либо callable.
        """
        self = self.normalize()
        other = other.normalize()

        if "calc_mass" not in self.table:
            self = self.calc_mass()
        if "calc_mass" not in other.table:
            other = other.calc_mass()

        s1 = self.drop_unassigned().normalize(how="sum")
        s2 = other.drop_unassigned().normalize(how="sum")

        df1 = pd.DataFrame()
        df1["cmass"] = s1.drop_unassigned().table["calc_mass"]
        df1["intens"] = s1.drop_unassigned().table["intensity"]

        df2 = pd.DataFrame()
        df2["cmass"] = s2.drop_unassigned().table["calc_mass"]
        df2["intens"] = s2.drop_unassigned().table["intensity"]

        res = df1.merge(df2, how="outer", on="cmass")
        res.fillna(0, inplace=True)

        a = res["intens_x"].values
        b = res["intens_y"].values

        a = a / np.sum(a)
        b = b / np.sum(b)

        if isinstance(mode, str):
            if mode == "jaccard":
                m1 = set(df1["cmass"].to_list())
                m2 = set(df2["cmass"].to_list())
                return len(m1 & m2) / len(m1 | m2)
            elif mode == "tanimoto":
                return np.dot(a, b) / (np.dot(a, a) + np.dot(b, b) - np.dot(a, b))
            elif mode == "cosine":
                return 1 - spatial.distance.cosine(a, b)
            else:
                raise Exception(f"There is no such mode: {mode}")
        else:
            return func(self.table, other.table)

    # -------------------------------------------------- дескрипторы формул

    @_copy
    def brutto(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1004-1036 Spectrum.brutto] Строка формулы."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        elems = self.find_elements()
        out = []
        for i, row in self.table.iterrows():
            s = ""
            for el in elems:
                if len(el.split("_")) == 2:
                    ele = f"({el})"
                else:
                    ele = el
                if row[el] == 1:
                    s = s + f"{ele}"
                elif row[el] > 0:
                    s = s + f"{ele}{int(row[el])}"
            out.append(s)

        self.table["brutto"] = out
        return self

    @_copy
    def cram(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1038-1074 Spectrum.cram] CRAM (Hertkorn et al., 2006).

        [NOM-EXT] Колонка называется ``CRAM_nom`` (суффикс ``_nom`` — пометка
        происхождения), чтобы не смешиваться с ``CRAM`` из
        ``pipeline.descriptors.formula_metrics`` в одном наборе данных.
        """
        if "DBE" not in self.table:
            self = self.dbe()

        def check(row):
            if row["DBE"] / row["C"] < 0.3 or row["DBE"] / row["C"] > 0.68:
                return False
            if row["DBE"] / row["H"] < 0.2 or row["DBE"] / row["H"] > 0.95:
                return False
            if row["O"] == 0:
                return False
            elif row["DBE"] / row["O"] < 0.77 or row["DBE"] / row["O"] > 1.75:
                return False
            return True

        table = self.copy().merge_isotopes().table
        self.table["CRAM_nom"] = table.apply(check, axis=1)
        return self

    @_copy
    def ai(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1076-1107 Spectrum.ai] Aromaticity index (Koch & Dittmar, 2006).

        [NOM-EXT] Колонка называется ``AI_nom`` (суффикс ``_nom`` — пометка
        происхождения): NOMspectra не клипует AI и допускает отрицательные
        значения, а ``formula_metrics`` HumSpectra клипует AI ≥ 0, поэтому
        одинаковые имена привели бы к смешению двух определений.
        """
        if "DBE_AI" not in self.table:
            self = self.dbe_ai()
        if "CAI" not in self.table:
            self = self.cai()

        self.table["AI_nom"] = self.table["DBE_AI"] / self.table["CAI"]

        clear = self.table["AI_nom"].values[np.isfinite(self.table["AI_nom"].values)]
        self.table["AI_nom"] = self.table["AI_nom"].replace(-np.inf, np.min(clear))
        self.table["AI_nom"] = self.table["AI_nom"].replace(np.inf, np.max(clear))
        self.table["AI_nom"] = self.table["AI_nom"].replace(np.nan, np.mean(clear))
        return self

    @_copy
    def cai(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1109-1132 Spectrum.cai] CAI = C − O − N − S − P."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        table = self.merge_isotopes().table
        for element in "CONSP":
            if element not in table:
                table[element] = 0

        self.table["CAI"] = table["C"] - table["O"] - table["N"] - table["S"] - table["P"]
        return self

    @_copy
    def dbe_ai(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1134-1157 Spectrum.dbe_ai] DBE_AI = 1 + C − O − S − 0.5(H+N+P)."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        table = self.merge_isotopes().table
        for element in "CHONPS":
            if element not in table:
                table[element] = 0

        self.table["DBE_AI"] = 1.0 + table["C"] - table["O"] - table["S"] - 0.5 * (
            table["H"] + table["N"] + table["P"])
        return self

    @_copy
    def dbe(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1159-1182 Spectrum.dbe] DBE = 1 + C − 0.5(H − N)."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        table = self.merge_isotopes().table
        for element in "CHON":
            if element not in table:
                table[element] = 0

        self.table["DBE"] = 1.0 + table["C"] - 0.5 * (table["H"] - table["N"])
        return self

    @_copy
    def dbe_o(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1184-1202 Spectrum.dbe_o] DBE − O."""
        if "DBE" not in self.table:
            self = self.dbe()
        table = self.merge_isotopes().table
        self.table["DBE-O"] = table["DBE"] - table["O"]
        return self

    @_copy
    def dbe_oc(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1204-1222 Spectrum.dbe_oc] (DBE − O)/C."""
        if "DBE" not in self.table:
            self = self.dbe()
        table = self.merge_isotopes().table
        self.table["DBE-OC"] = (table["DBE"] - table["O"]) / table["C"]
        return self

    @_copy
    def hc_oc(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1224-1243 Spectrum.hc_oc] H/C и O/C."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        table = self.merge_isotopes().table
        self.table["H/C"] = table["H"] / table["C"]
        self.table["O/C"] = table["O"] / table["C"]
        return self

    @_copy
    def kendrick(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1245-1264 Spectrum.kendrick] Ke и KMD (CH2 = 14)."""
        if "calc_mass" not in self.table:
            self = self.calc_mass()

        self.table["Ke"] = self.table["calc_mass"] * 14 / 14.01565
        self.table["KMD"] = np.floor(self.table["calc_mass"].values) - np.array(self.table["Ke"].values)
        self.table.loc[self.table["KMD"] <= 0, "KMD"] = self.table.loc[self.table["KMD"] <= 0, "KMD"] + 1
        return self

    @_copy
    def nosc(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1266-1302 Spectrum.nosc] NOSC (Boye et al., 2017)."""
        if "assign" not in self.table:
            raise Exception("Spectrum is not assigned")

        table = self.merge_isotopes().table
        for element in "CHONS":
            if element not in table:
                table[element] = 0

        self.table["NOSC"] = 4.0 - (table["C"] * 4 + table["H"] - table["O"] * 2 -
                                    table["N"] * 3 - table["S"] * 2) / table["C"]
        return self

    @_copy
    def mol_class(self, how: Optional[str] = None) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1304-1414 Spectrum.mol_class] Молекулярные классы.

        ``how``: ``kellerman``, ``perminova`` либо ``laszakovits`` (по умолчанию).
        """
        if "AI_nom" not in self.table:
            self = self.ai()
        if "H/C" not in self.table or "O/C" not in self.table:
            self = self.hc_oc()

        table = self.merge_isotopes().table
        for element in "CHON":
            if element not in table:
                table[element] = 0

        def get_zone_kell(row):
            if row["H/C"] >= 1.5:
                if row["O/C"] < 0.3 and row["N"] == 0:
                    return "lipids"
                elif row["N"] >= 1:
                    return "N-satureted"
                else:
                    return "aliphatics"
            elif row["H/C"] < 1.5 and row["AI_nom"] < 0.5:
                if row["O/C"] <= 0.5:
                    return "unsat_lowOC"
                else:
                    return "unsat_highOC"
            elif 0.5 < row["AI_nom"] <= 0.67:
                if row["O/C"] <= 0.5:
                    return "aromatic_lowOC"
                else:
                    return "aromatic_highOC"
            elif row["AI_nom"] > 0.67:
                if row["O/C"] <= 0.5:
                    return "condensed_lowOC"
                else:
                    return "condensed_highOC"
            else:
                return "undefinded"

        def get_zone_perm(row):
            if row["O/C"] < 0.5:
                if row["H/C"] < 1:
                    return "condensed_tanins"
                elif row["H/C"] < 1.4:
                    return "phenylisopropanoids"
                elif row["H/C"] < 1.8:
                    return "terpenoids"
                elif row["H/C"] <= 2.2:
                    if row["O/C"] < 0.25:
                        return "lipids"
                    else:
                        return "proteins"
                else:
                    return "undefinded"
            elif row["O/C"] <= 1:
                if row["H/C"] < 1.4:
                    return "hydrolyzable_tanins"
                elif row["H/C"] <= 2.2:
                    return "carbohydrates"
                else:
                    return "undefinded"
            else:
                return "undefinded"

        def get_zone_lasz(row):
            if 0.86 <= row["H/C"] <= 1.34 and 0.21 <= row["O/C"] <= 0.44:
                return "lignin"
            elif 0.7 <= row["H/C"] <= 1.01 and 0.16 <= row["O/C"] <= 0.84:
                return "tannin"
            elif 1.33 <= row["H/C"] <= 1.84 and 0.17 <= row["O/C"] <= 0.48:
                return "peptide"
            elif 1.34 <= row["H/C"] <= 2.18 and 0.01 <= row["O/C"] <= 0.35:
                return "lipid"
            elif 1.53 <= row["H/C"] <= 2.2 and 0.56 <= row["O/C"] <= 1.23:
                return "carbohydrate"
            elif 1.62 <= row["H/C"] <= 2.35 and 0.56 <= row["O/C"] <= 0.95:
                return "aminosugar"
            else:
                return "undefinded"

        if how == "perminova":
            self.table["class"] = table.apply(get_zone_perm, axis=1)
        elif how == "kellerman":
            self.table["class"] = table.apply(get_zone_kell, axis=1)
        else:
            self.table["class"] = table.apply(get_zone_lasz, axis=1)
        return self

    @_copy
    def get_mol_class(self, how_average: str = "weight",
                      how: Optional[str] = None) -> pd.DataFrame:
        """[NOM-SRC: spectrum.py:1416-1487 Spectrum.get_mol_class] Доли классов."""
        self = self.drop_unassigned().mol_class(how=how)
        count_density = len(self.table)
        sum_density = self.table["intensity"].sum()

        out = []
        if how == "perminova":
            zones = ["condensed_tanins", "hydrolyzable_tanins", "phenylisopropanoids",
                     "terpenoids", "lipids", "proteins", "carbohydrates", "undefinded"]
        elif how == "kellerman":
            zones = ["unsat_lowOC", "unsat_highOC", "condensed_lowOC", "condensed_highOC",
                     "aromatic_lowOC", "aromatic_highOC", "aliphatics", "lipids",
                     "N-satureted", "undefinded"]
        else:
            zones = ["aminosugar", "carbohydrate", "lignin", "lipid", "peptide", "tannin",
                     "undefinded"]

        for zone in zones:
            if how_average == "count":
                out.append([zone, len(self.table.loc[self.table["class"] == zone]) / count_density])
            elif how_average == "weight":
                out.append([zone, self.table.loc[self.table["class"] == zone, "intensity"].sum() / sum_density])
            else:
                raise ValueError(f"how_average should be count or intensity not {how_average}")

        return pd.DataFrame(data=out, columns=["class", "density"])

    @_copy
    def get_dbe_vs_o(self, olim: Optional[Tuple[int, int]] = None, draw: bool = True,
                     ax=None, **kwargs) -> Tuple[float, float]:
        """[NOM-SRC: spectrum.py:1489-1562 Spectrum.get_dbe_vs_o] Линейная связь DBE и nO."""
        if "DBE" not in self.table:
            self = self.dbe()

        self = self.drop_unassigned()
        if olim is None:
            no = list(range(int(self.table["O"].min()) + 5, int(self.table["O"].max()) - 5))
        else:
            no = list(range(olim[0], olim[1]))

        dbe_o = []
        for i in no:
            dbes = self.table.loc[self.table["O"] == i, "DBE"]
            intens = self.table.loc[self.table["O"] == i, "intensity"]
            dbe_o.append((dbes * intens).sum() / intens.sum())

        def linear(x, a, b):
            return a * x + b

        x = np.array(no)
        y = np.array(dbe_o)
        popt, pcov = curve_fit(linear, x, y)
        residuals = y - linear(x, *popt)
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        if draw:
            import matplotlib.pyplot as plt
            if ax is None:
                fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
            ax.scatter(x, y, **kwargs)
            ax.plot(x, linear(x, *popt),
                    label=f"y={round(popt[0], 2)}x + {round(popt[1], 1)} R2={round(r_squared, 4)}",
                    **kwargs)
            ax.set_xlim(4)
            ax.set_ylim(5)
            ax.set_xlabel("number of oxygen")
            ax.set_ylabel("DBE average")
            ax.legend()

        return popt[0], popt[1]

    @_copy
    def get_squares_vk(self, how_average: str = "weight", ax=None, draw: bool = False) -> pd.DataFrame:
        """[NOM-SRC: spectrum.py:1564-1643 Spectrum.get_squares_vk] 20 квадратов Ван-Кревелена."""
        if "H/C" not in self.table or "O/C" not in self.table:
            self = self.hc_oc().drop_unassigned()

        d_table = []
        sq = []

        for y in [(1.8, 2.2), (1.4, 1.8), (1, 1.4), (0.6, 1), (0, 0.6)]:
            hc = []
            for x in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1)]:
                temp = copy.deepcopy(self)
                temp.table = temp.table.loc[(temp.table["O/C"] >= x[0]) & (temp.table["O/C"] < x[1]) &
                                            (temp.table["H/C"] >= y[0]) & (temp.table["H/C"] < y[1])]
                if how_average == "count":
                    res = len(temp) / len(self)
                    hc.append(res)
                    sq.append(res)
                elif how_average == "weight":
                    res = temp.table["intensity"].sum() / self.table["intensity"].sum()
                    hc.append(res)
                    sq.append(res)
            d_table.append(hc)

        out = pd.DataFrame(data=d_table, columns=["0-0.25", "0,25-0.5", "0.5-0.75", "0.75-1"],
                           index=["1.8-2.2", "1.4-1.8", "1-1.4", "0.6-1", "0-0.6"])

        if draw:
            import matplotlib.pyplot as plt
            import seaborn as sns
            if ax is None:
                fig, ax = plt.subplots(figsize=(4, 4), dpi=75)
            sns.heatmap(out.round(4), cmap="coolwarm", annot=True, linewidths=.5, ax=ax)
            bottom, top = ax.get_ylim()
            plt.yticks(rotation=0)
            plt.xticks(rotation=90)
            ax.set_ylim(bottom + 0.5, top - 0.5)
            ax.set_xlabel("O/C")
            ax.set_ylabel("H/C")

        square = pd.DataFrame()
        square["value"] = sq
        square["square"] = [5, 10, 15, 20, 4, 9, 14, 19, 3, 8, 13, 18, 2, 7, 12, 17, 1, 6, 11, 16]
        return square.sort_values(by="square").reset_index(drop=True)

    @_copy
    def get_mol_metrics(self, metrics: Optional[Sequence[str]] = None,
                        func: Optional[str] = None) -> pd.DataFrame:
        """[NOM-SRC: spectrum.py:1645-1694 Spectrum.get_mol_metrics] Средние метрики.

        ``func``: ``weight`` (по умолчанию, взвешивание по интенсивности), ``mean``,
        ``median``, ``max``, ``min``, ``std``.
        """
        self = self.calc_all_metrics().drop_unassigned().normalize()

        if metrics is None:
            metrics = set(self.table.columns) - set(["intensity", "calc_mass", "rel_error", "abs_error",
                                                     "assign", "charge", "class", "brutto", "Ke", "KMD"])

        res = []
        metrics = np.sort(np.array(list(metrics)))

        if func is None:
            func = "weight"

        func_dict = {
            "mean": lambda col: np.average(self.table[col]),
            "weight": lambda col: np.average(self.table[col], weights=self.table["intensity"]),
            "median": lambda col: np.median(self.table[col]),
            "max": lambda col: np.max(self.table[col]),
            "min": lambda col: np.min(self.table[col]),
            "std": lambda col: np.std(self.table[col]),
        }
        if func not in func_dict:
            raise ValueError(f"not correct value - {func}")
        f = func_dict[func]

        for col in metrics:
            try:
                res.append([col, f(col)])
            except Exception:  # noqa: BLE001 — как в оригинале: пропуск нечисловых колонок
                res.append([col, np.nan])

        return pd.DataFrame(data=res, columns=["metric", "value"])

    @_copy
    def calc_all_metrics(self) -> "NomSpectrum":
        """[NOM-SRC: spectrum.py:1696-1721 Spectrum.calc_all_metrics] Все дескрипторы."""
        self = self.calc_mass()
        self = self.calc_error()
        self = self.dbe()
        self = self.dbe_o()
        self = self.ai()
        self = self.dbe_oc()
        self = self.dbe_ai()
        self = self.mol_class()
        self = self.hc_oc()
        self = self.cai()
        self = self.cram()
        self = self.nosc()
        self = self.brutto()
        self = self.kendrick()
        return self

    # ------------------------------------------------------ доступ к таблице

    def head(self, num: Optional[int] = None) -> pd.DataFrame:
        """[NOM-SRC: spectrum.py:1727-1744 Spectrum.head]"""
        return self.table.head() if num is None else self.table.head(num)

    def tail(self, num: Optional[int] = None) -> pd.DataFrame:
        """[NOM-SRC: spectrum.py:1746-1763 Spectrum.tail]"""
        return self.table.tail() if num is None else self.table.tail(num)

    def __len__(self) -> int:
        """[NOM-SRC: spectrum.py:1765-1774 Spectrum.__len__]"""
        return len(self.table)

    def __getitem__(self, item):
        """[NOM-SRC: spectrum.py:1776-1785 Spectrum.__getitem__]"""
        return self.table[item]

    def __repr__(self) -> str:
        """[NOM-SRC: spectrum.py:1787-1797 Spectrum.__repr__]"""
        return self.table[["mass", "intensity"]].__repr__()

    def __str__(self) -> str:
        """[NOM-SRC: spectrum.py:1799-1809 Spectrum.__str__]"""
        return self.table[["mass", "intensity"]].__str__()

    # ----------------------------------------------------------- провенанс

    def content_hash(self) -> str:
        """[NOM-EXT] Хэш таблицы (без метаданных) для провенанса HumSpectra."""
        from ..core.hashing import hash_frame
        return hash_frame(self.table)

    def sha256(self) -> str:
        """[NOM-EXT] Хэш таблицы и метаданных; используется как ``output_hash`` шага."""
        from ..core.hashing import hash_frame, hash_json
        try:
            meta_hash = hash_json(dict(self.metadata))
        except TypeError:
            meta_hash = hash_json({k: repr(v) for k, v in sorted(dict(self.metadata).items())})
        return f"{hash_frame(self.table)}:{meta_hash}"

    def metrics_snapshot(self) -> Dict[str, object]:
        """[NOM-EXT] Краткая сводка для qc/provenance (без больших таблиц)."""
        t = self.table
        out: Dict[str, object] = {"n_rows": int(len(t))}
        if "assign" in t:
            out["assigned"] = int(t["assign"].sum())
        if "rel_error" in t:
            r = pd.to_numeric(t["rel_error"], errors="coerce").dropna()
            out["rel_error_rms_ppm"] = float(np.sqrt(np.mean(r ** 2))) if len(r) else None
            out["rel_error_median_ppm"] = float(np.median(r)) if len(r) else None
        if "calc_mass" in t:
            out["n_calc_mass"] = int(t["calc_mass"].notna().sum())
        return out
