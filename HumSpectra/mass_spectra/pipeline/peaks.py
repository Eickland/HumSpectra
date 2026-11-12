"""
Чтение профильных mzML и выделение пиков с порогом по локальному S/N.
"""
import base64
import warnings
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .noise import local_noise


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _read_mzml_builtin(path, ms_level=1):
    out = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if _local(el.tag) != "spectrum":
            continue
        level = None
        for cv in el:
            if _local(cv.tag) == "cvParam" and cv.get("accession") == "MS:1000511":
                level = int(cv.get("value"))
        if level == ms_level:
            mz = it = None
            for bda in el.iter():
                if _local(bda.tag) != "binaryDataArray":
                    continue
                acc = {c.get("accession") for c in bda if _local(c.tag) == "cvParam"}
                if acc & {"MS:1002312", "MS:1002313", "MS:1002314"}:
                    raise ValueError(f"{path}: numpress не поддерживается встроенным чтением — установите pyopenms")
                raw = base64.b64decode(next(c for c in bda if _local(c.tag) == "binary").text or "")
                if "MS:1000574" in acc:
                    raw = zlib.decompress(raw)
                arr = np.frombuffer(raw, dtype="<f8" if "MS:1000523" in acc else "<f4").astype(float)
                if "MS:1000514" in acc:
                    mz = arr
                elif "MS:1000515" in acc:
                    it = arr
            if mz is not None and it is not None:
                out.append((mz, it))
        el.clear()
    return out


def read_profile(path, ms_level: int = 1, use_pyopenms: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Профильный спектр уровня ms_level из mzML.

    Несколько сканов на одной сетке m/z суммируются (усреднение профиля до выделения пиков);
    сканы на разных сетках не объединяются — берётся скан с наибольшим числом точек.

    Parameters
    ----------
    path: str | Path
        Путь к mzML
    use_pyopenms: bool
        Optional. None — pyopenms, если установлен, иначе встроенное чтение (numpy)

    Return
    ------
    (mz, intensity, число сканов)
    """
    spectra = None
    if use_pyopenms is not False:
        try:
            from pyopenms import MSExperiment, MzMLFile  # type: ignore
            exp = MSExperiment()
            MzMLFile().load(str(path), exp)
            spectra = [tuple(np.asarray(a, float) for a in s.get_peaks()) for s in exp if s.getMSLevel() == ms_level]
        except ImportError:
            if use_pyopenms:
                raise
    if spectra is None:
        spectra = _read_mzml_builtin(path, ms_level)
    if not spectra:
        raise ValueError(f"{path}: нет спектров MS{ms_level}")
    if len(spectra) == 1:
        return spectra[0][0], spectra[0][1], 1
    if all(len(s[0]) == len(spectra[0][0]) and np.allclose(s[0], spectra[0][0]) for s in spectra):
        return spectra[0][0], np.sum([s[1] for s in spectra], axis=0), len(spectra)
    warnings.warn(f"{path}: {len(spectra)} сканов на разных сетках m/z — используется самый длинный")
    s = max(spectra, key=lambda t: len(t[0]))
    return s[0], s[1], len(spectra)


def looks_centroided(mz: np.ndarray, max_rel_step: float = 2e-6) -> bool:
    """Та же эвристика, что raw_data_process._looks_centroided: шаг между точками профиля ~1e-7·m/z."""
    mz = np.asarray(mz, float)
    return len(mz) > 10 and float(np.median(np.diff(mz) / mz[:-1])) > max_rel_step


def pick_peaks(mz: np.ndarray, intensity: np.ndarray, noise: Optional[np.ndarray] = None,
               sn: float = 6.0, noise_window: float = 50.0) -> pd.DataFrame:
    """
    Пики профиля: локальные максимумы с вершиной >= sn·локальный шум. Верхнего среза нет.

    Центроид — вершина параболы по логарифмам интенсивностей трёх верхних точек (для гауссова
    пика это точная вершина); если соседние точки нулевые — обычная парабола. Интенсивность — высота вершины.

    Parameters
    ----------
    mz, intensity: np.ndarray
        Профиль (по возрастанию m/z)
    noise: np.ndarray
        Optional. Шум в каждой точке; None — noise.local_noise(mz, intensity, noise_window)
    sn: float
        Optional. Default 6. Порог S/N по локальному шуму

    Return
    ------
    pd.DataFrame: mz, intensity, noise, SN, apex (индекс точки вершины)
    """
    mz = np.asarray(mz, float)
    I = np.asarray(intensity, float)
    if noise is None:
        noise, _, _ = local_noise(mz, I, noise_window)
    mid = I[1:-1]
    k = np.where((mid >= I[:-2]) & (mid > I[2:]) & (mid >= sn * noise[1:-1]))[0] + 1
    y0, y1, y2 = I[k - 1], I[k], I[k + 1]
    pos = (y0 > 0) & (y2 > 0)
    l0, l1, l2 = (np.log(np.where(pos, v, 1.0)) for v in (y0, y1, y2))
    den_l = l0 - 2 * l1 + l2
    den = y0 - 2 * y1 + y2
    use_log = pos & (den_l < 0)
    d = np.where(use_log, 0.5 * (l0 - l2) / np.where(use_log, den_l, -1.0),
                 np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0))
    d = np.clip(d, -0.5, 0.5)
    step = (mz[k + 1] - mz[k - 1]) / 2
    height = np.where(use_log, np.exp(l1 - 0.25 * (l0 - l2) * d), y1)
    out = pd.DataFrame({"mz": mz[k] + d * step, "intensity": height, "noise": noise[k], "apex": k})
    out["SN"] = out["intensity"] / out["noise"]
    return out.reset_index(drop=True)
