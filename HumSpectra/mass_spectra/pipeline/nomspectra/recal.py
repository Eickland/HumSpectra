"""Порт ``nomspectra/recal.py`` → HumSpectra.

[NOM-SRC: recal.py:30-453] Докорректировка шкалы масс по карте ошибок:
``recallibrate`` и ``ErrorTable`` (assign / mass-difference / etalon + KDE).

Стадии: ``calibrate/nom_error_table`` и ``calibrate/nom_recalibrate``
(см. ``pipeline/stages/nom_runners.py``).
"""
from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import scipy.stats as st

from .brutto import gen_from_brutto
from .spectrum import NomSpectrum


def recallibrate(spec: NomSpectrum,
                 error_table: Optional["ErrorTable"] = None,
                 how: str = "assign",
                 mode: str = "-",
                 draw: bool = True) -> NomSpectrum:
    """[NOM-SRC: recal.py:30-91 recallibrate] Применить карту ошибок к массам.

    ``how``: ``assign`` (по ошибкам приписывания), ``mdm`` (карта разностей масс)
    либо путь к эталонному спектру NOMspectra. После применения масс формулы
    становятся неактуальны — в NOMspectra требуется повторный ``assign``
    (в HumSpectra это делает ``calibrate/nom_recalibrate`` при ``reassign=True``).
    """
    spec = spec.copy()

    if error_table is None:
        if how == "assign":
            error_table = ErrorTable().assign_error(spec, show_map=draw, mode=mode)
        elif how == "mdm":
            error_table = ErrorTable().massdiff_error(spec, show_map=draw)
        else:
            etalon = NomSpectrum.read_csv(filename=how)
            error_table = ErrorTable().etalon_error(spec=spec, etalon=etalon, show_map=draw)

    err = copy.deepcopy(error_table.table)
    spec.table = spec.table.reset_index(drop=True)
    wide = len(err)

    min_mass = err["mass"].min()
    max_mass = err["mass"].max()
    a = np.linspace(min_mass, max_mass, wide + 1)

    for i in range(wide):
        for ind in spec.table.loc[(spec.table["mass"] > a[i]) & (spec.table["mass"] <= a[i + 1])].index:
            mass = spec.table.loc[ind, "mass"]
            e = mass * err.loc[i, "ppm"] / 1000000
            spec.table.loc[ind, "mass"] = spec.table.loc[ind, "mass"] + e

    spec.metadata.add({"recallibrate": how})
    return spec


class ErrorTable(object):
    """[NOM-SRC: recal.py:94-453 ErrorTable] Карта ошибки (ppm) от массы."""

    def __init__(self, table: Optional[pd.DataFrame] = None) -> None:
        self.table = table

    @staticmethod
    def md_error_map(spec: NomSpectrum, ppm: float = 3) -> pd.DataFrame:
        """[NOM-SRC: recal.py:114-172 ErrorTable.md_error_map] Карта разностей масс.

        Общие нейтральные потери CH2, CO, CH2O, C2HO, H2O, CO2, взятые 1–9 раз.
        """
        df = pd.DataFrame({"C": [1, 1, 1, 2, 0, 1],
                           "H": [2, 0, 2, 1, 2, 0],
                           "O": [0, 1, 1, 1, 1, 2]})

        dif_masses = gen_from_brutto(df)["calc_mass"].values
        dif = np.unique([dif_masses * i for i in range(1, 10)])

        data = copy.deepcopy(spec.table)
        masses = data["mass"].values

        data = data.sort_values(by="intensity", ascending=False).reset_index(drop=True)
        if len(data) > 1000:
            data = data[:1000]
        data = data.sort_values(by="mass").reset_index(drop=True)

        data_error = []
        for index, row in data.iterrows():
            mass = row["mass"]
            for i in dif:
                mz = mass + i

                idx = np.searchsorted(masses, mz, side="left")
                if idx > 0 and (idx == len(masses) or np.fabs(mz - masses[idx - 1]) < np.fabs(mz - masses[idx])):
                    idx -= 1

                if np.fabs(masses[idx] - mz) / mz * 1e6 <= ppm:
                    data_error.append([mass, (masses[idx] - mz) / mz * 1000000])

        return pd.DataFrame(data=data_error, columns=["mass", "ppm"])

    @staticmethod
    def fit_kernel(f: np.ndarray, mass: np.ndarray, err_ppm: float = 3,
                   show_map: bool = True) -> pd.DataFrame:
        """[NOM-SRC: recal.py:174-226 ErrorTable.fit_kernel] Максимум KDE для каждого столбца.

        Затем ``savgol_filter(window=31, order=3)`` и масса = linspace(min, max, 100).
        """
        df = pd.DataFrame(f, index=np.linspace(err_ppm, -err_ppm, 100))

        out = []
        for i in df.columns:
            max_kernel = df[i].quantile(q=0.95)
            ppm = df.loc[df[i] > max_kernel].index.values
            out.append([i, np.mean(ppm)])
        kde_err = pd.DataFrame(data=out, columns=["i", "ppm"])

        kde_err["ppm"] = savgol_filter(kde_err["ppm"], 31, 3)

        xmin = min(mass)
        xmax = max(mass)

        kde_err["mass"] = np.linspace(xmin, xmax, 100)

        ymin = -err_ppm
        ymax = err_ppm

        if show_map:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(4, 4), dpi=75)
            ax = fig.gca()
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.imshow(df, extent=[xmin, xmax, ymin, ymax], aspect="auto")
            ax.plot(kde_err["mass"], kde_err["ppm"], c="r")
            ax.set_xlabel("m/z, Da")
            ax.set_ylabel("error, ppm")

        return kde_err

    @staticmethod
    def kernel_density_map(df_error: pd.DataFrame, ppm: float = 3) -> np.ndarray:
        """[NOM-SRC: recal.py:228-268 ErrorTable.kernel_density_map] KDE 100×100 и rot90."""
        x = np.array(df_error["mass"])
        y = np.array(df_error["ppm"])

        xmin = min(x)
        xmax = max(x)

        ymin = -ppm
        ymax = ppm

        xx, yy = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]

        positions = np.vstack([xx.ravel(), yy.ravel()])
        values = np.vstack([x, y])
        kernel = st.gaussian_kde(values)
        kdm = np.reshape(kernel(positions).T, xx.shape)
        kdm = np.rot90(kdm)

        return kdm

    @staticmethod
    def assign_error(spec: NomSpectrum, ppm: float = 3,
                     brutto_dict: dict = None,
                     mode: str = "-", show_map: bool = True) -> "ErrorTable":
        """[NOM-SRC: recal.py:270-314 ErrorTable.assign_error] Ошибка по приписыванию.

        Собственная библиотека ``C 4–29, H 4–59, O 0–19`` и допуск ``ppm``;
        ошибка берётся с обратным знаком (``ppm`` - ``rel_error``), затем KDE.
        """
        if brutto_dict is None:
            brutto_dict = {"C": (4, 30), "H": (4, 60), "O": (0, 20)}

        spectr = copy.deepcopy(spec)
        spectr = spectr.assign(rel_error=ppm, brutto_dict=brutto_dict, sign=mode)
        spectr = spectr.calc_mass().calc_error()

        error_table = spectr.table
        error_table = error_table.loc[:, ["mass", "rel_error"]]
        error_table.columns = ["mass", "ppm"]
        error_table["ppm"] = -error_table["ppm"]
        error_table = error_table.dropna()

        kdm = ErrorTable.kernel_density_map(df_error=error_table)
        err = ErrorTable.fit_kernel(f=kdm, show_map=show_map,
                                    mass=spectr.drop_unassigned().table["mass"].values)
        err = ErrorTable(err).extrapolate((spec.table["mass"].min(), spec.table["mass"].max()))
        return err

    @staticmethod
    def massdiff_error(spec: NomSpectrum, show_map: bool = True) -> "ErrorTable":
        """[NOM-SRC: recal.py:316-349 ErrorTable.massdiff_error] Собственная калибровка по MDM.

        Smirnov et al., Anal. Chem. 2019, 91, 3350–3358.
        """
        spec = copy.deepcopy(spec)
        mde = ErrorTable.md_error_map(spec=spec)
        kdm = ErrorTable.kernel_density_map(df_error=mde)
        err = ErrorTable.fit_kernel(f=kdm, show_map=show_map, mass=spec.table["mass"].values)

        err = ErrorTable(err)
        err.table["ppm"] = err.table["ppm"] - err.table.loc[0, "ppm"]
        return err

    @staticmethod
    def etalon_error(spec: NomSpectrum, etalon: NomSpectrum, quart: float = 0.9,
                     ppm: float = 3, show_map: bool = True) -> "ErrorTable":
        """[NOM-SRC: recal.py:351-413 ErrorTable.etalon_error] Ошибка по эталонному спектру."""
        et = copy.deepcopy(etalon.table)["mass"].to_list()
        df = copy.deepcopy(spec.table)

        min_mass = df["mass"].min()
        max_mass = df["mass"].max()
        a = np.linspace(min_mass, max_mass, 101)

        treshold = df["intensity"].quantile(quart)
        df = df.loc[df["intensity"] > treshold].reset_index(drop=True)
        df["cal"] = 0.0

        for i in range(0, len(df)):
            min_mass = df.loc[i, "mass"] * (1 - ppm / 1000000)
            max_mass = df.loc[i, "mass"] * (1 + ppm / 1000000)
            for mass in et:
                if mass > min_mass and mass < max_mass:
                    df.loc[i, "cal"] = mass

        df = df.loc[df["cal"] > 0]
        df["dif"] = df["cal"] - df["mass"]
        df["ppm"] = df["dif"] / df["mass"] * 1000000

        error_table = df.loc[:, ["mass", "ppm"]]
        error_table = error_table.dropna()

        kdm = ErrorTable.kernel_density_map(df_error=error_table)
        err = ErrorTable.fit_kernel(f=kdm, show_map=show_map, mass=spec.table["mass"].values)
        return ErrorTable(err)

    def extrapolate(self, ranges: Optional[Tuple[float, float]] = None) -> "ErrorTable":
        """[NOM-SRC: recal.py:415-440 ErrorTable.extrapolate] Линейная интерполяция на 100 масс."""
        if ranges is None:
            ranges = [self.table["mass"].min(), self.table["mass"].max()]

        interpolation_range = np.linspace(ranges[0], ranges[1], 100)
        linear_interp = interp1d(self.table["mass"], self.table["ppm"],
                                 bounds_error=False, fill_value="extrapolate")
        linear_results = linear_interp(interpolation_range)
        err = pd.DataFrame()
        err["mass"] = interpolation_range
        err["ppm"] = linear_results
        return ErrorTable(err)

    def show_error(self) -> None:
        """[NOM-SRC: recal.py:442-450 ErrorTable.show_error] График карты ошибки."""
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4), dpi=75)
        ax.plot(self.table["mass"], self.table["ppm"])
        ax.set_xlabel("m/z, Da")
        ax.set_ylabel("error, ppm")
