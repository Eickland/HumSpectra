"""Порт ``nomspectra/spectra.py`` → HumSpectra.

[NOM-SRC: spectra.py:33-365 SpectrumList] Список спектров и групповые расчёты:
чтение/запись папки, матрица сходства, средние метрики, плотности классов и
квадратов Ван-Кревелена.

Используется уровнями серии (``run_nom_batch``) и CLI-сводками, не стадиями
одного спектра.
"""
from __future__ import annotations

import json
import os
from collections import UserList
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .spectrum import NomSpectrum


class NomSpectrumList(UserList):
    """[NOM-SRC: spectra.py:33-56 SpectrumList] Список ``NomSpectrum``."""

    def __init__(self, spectra: Optional[List[NomSpectrum]] = None):
        spectra = [] if spectra is None else list(spectra)
        t = type(NomSpectrum())
        for spec in spectra:
            if isinstance(spec, t) is False:
                raise Exception(f"NomSpectrumList must contain only NomSpectrum objects, not {type(spec)}")
        super().__init__(spectra)
        self.data: List[NomSpectrum]

    @staticmethod
    def read_json(filename: Union[Path, str]) -> "NomSpectrumList":
        """[NOM-SRC: spectra.py:58-81 SpectrumList.read_json]"""
        specs = NomSpectrumList()
        with open(filename, "rb") as data:
            res = json.load(data)
        for i in res:
            specs.append(NomSpectrum(table=pd.DataFrame(i["table"]), metadata=i["metadata"]))
        return specs

    def to_json(self, filename: Union[Path, str]) -> None:
        """[NOM-SRC: spectra.py:83-100 SpectrumList.to_json]"""
        res = []
        for spec in self:
            out = {"metadata": dict(spec.metadata)}
            out["table"] = spec.table.to_dict()
            res.append(out)
        with open(filename, "w") as f:
            json.dump(res, f)

    def to_csv(self, folder: Union[Path, str]) -> None:
        """[NOM-SRC: spectra.py:102-114 SpectrumList.to_csv]"""
        for spec in self:
            name = f'{spec.metadata["name"]}.csv'
            spec.table.to_csv(os.path.join(folder, name))

    @staticmethod
    def read_csv(folder: Union[Path, str]) -> "NomSpectrumList":
        """[NOM-SRC: spectra.py:116-139 SpectrumList.read_csv] Все ``*.csv``/``*.txt`` папки."""
        specs = NomSpectrumList()
        for file in os.listdir(folder):
            if file[-3:].lower() == "txt" or file[-3:].lower() == "csv":
                specs.append(NomSpectrum.read_csv(filename=os.path.join(folder, file)))
        return specs

    def get_names(self) -> Sequence:
        """[NOM-SRC: spectra.py:141-150 SpectrumList.get_names]"""
        return [spec.metadata["name"] for spec in self]

    def get_simmilarity(self, mode: str = "cosine", symmetric=True) -> np.ndarray:
        """[NOM-SRC: spectra.py:152-186 SpectrumList.get_simmilarity] Матрица сходства."""
        spec_num = len(self)
        values = np.eye(spec_num)

        for x in range(spec_num):
            if symmetric:
                for y in range(x + 1, spec_num):
                    values[x, y] = self[x].simmilarity(self[y], mode=mode)
            else:
                for y in range(spec_num):
                    values[x, y] = self[x].simmilarity(self[y], mode=mode)

        if symmetric:
            values = values + values.T - np.diag(np.diag(values))
        return values

    def get_mol_metrics(self, metrics: Optional[Sequence[str]] = None,
                        func: Optional[str] = None) -> pd.DataFrame:
        """[NOM-SRC: spectra.py:188-220 SpectrumList.get_mol_metrics]"""
        metrics_table = pd.DataFrame()
        names = []
        index = None

        for i, spec in enumerate(self):
            metr = spec.get_mol_metrics(metrics=metrics, func=func)
            names.append(spec.metadata["name"])
            if i == 0:
                index = metr["metric"].values
            metrics_table[spec.metadata["name"]] = metr["value"]

        metrics_table.index = index
        metrics_table.columns = names
        return metrics_table

    def get_square_vk(self, how_average: str = "weight") -> pd.DataFrame:
        """[NOM-SRC: spectra.py:222-250 SpectrumList.get_square_vk]"""
        square_vk = pd.DataFrame()
        index = None
        for i, spec in enumerate(self):
            square_dens = spec.get_squares_vk(how_average=how_average)
            if i == 0:
                index = square_dens["square"].values
            square_vk[spec.metadata["name"]] = square_dens["value"]
        square_vk.index = index
        return square_vk

    def get_mol_density(self, how_average: str = "weight",
                        how: Optional[str] = None) -> pd.DataFrame:
        """[NOM-SRC: spectra.py:252-283 SpectrumList.get_mol_density]"""
        mol_density = pd.DataFrame()
        index = None
        for i, spec in enumerate(self):
            mol_dens_spec = spec.get_mol_class(how_average=how_average, how=how)
            if i == 0:
                index = mol_dens_spec["class"].values
            mol_density[spec.metadata["name"]] = mol_dens_spec["density"]
        mol_density.index = index
        return mol_density

    def draw_mol_density(self, mol_density: Optional[pd.DataFrame] = None, ax=None, **kwargs) -> None:
        """[NOM-SRC: spectra.py:285-321 SpectrumList.draw_mol_density]"""
        import matplotlib.pyplot as plt

        if mol_density is None:
            mol_density = self.get_mol_density()
        if ax is None:
            fig, ax = plt.subplots(figsize=(4, 4), dpi=75)

        width = 0.35
        labels = mol_density.columns
        bottom = np.zeros(len(labels))
        for key in mol_density.index:
            val = [mol_density.at[key, i] for i in labels]
            ax.bar(labels, val, width, label=key, bottom=bottom)
            bottom = bottom + np.array(val)

        ax.set_xticklabels(labels, rotation=90, ha="right")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(reversed(handles), reversed(labels), loc="center left", bbox_to_anchor=(1, 0.5))

    def draw_simmilarity(self, mode: str = "cosine", values: Optional[np.ndarray] = None,
                         ax=None, annot: bool = True, **kwargs) -> None:
        """[NOM-SRC: spectra.py:323-361 SpectrumList.draw_simmilarity]"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if values is None:
            values = self.get_simmilarity(mode=mode)
        if ax is None:
            fig, ax = plt.subplots(figsize=(len(self), len(self)), dpi=75)

        axis_labels = []
        for i, spec in enumerate(self):
            axis_labels.append(spec.metadata["name"] if "name" in spec.metadata else i)

        sns.heatmap(np.array(values), vmin=0, vmax=1, cmap="viridis", annot=annot, ax=ax,
                    xticklabels=axis_labels, yticklabels=axis_labels)
        plt.title(mode)
