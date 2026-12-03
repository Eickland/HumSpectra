"""Базовая линия УФ-спектров: legacy-сдвиг, нулевая точка, ALS (P0)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from pandas import DataFrame
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .base import as_series, frame_from

def base_recall_uv(data: DataFrame) -> DataFrame:
    """
    :param data: DataFrame, уф спектр
    :return: data_copy: DataFrame, рекалиброванный уф спектр
    Функция добавляет базовую линию: рассчитывает минимальное значение и добвляет модуль ко всему спектру.
    Также функция добавляет флаг в метаданные спектра - "recall", и устанавливает значение как True

    .. deprecated::
        Это исторический способ: он сдвигает весь спектр на ``1.001·abs(min)``,
        а не вычитает нулевую точку. Для новых расчётов используйте
        :func:`correct_baseline` (``method="null_point"``). Поведение сохранено
        для воспроизводимости старых результатов.
    """
    data_copy = data.copy()
    min_value = data_copy.min()
    data_copy.attrs['recall'] = True

    return data_copy + 1.001 * abs(min_value)

def als_baseline(y: Sequence[float], lam: float = 1e5, p: float = 0.01,
                 n_iter: int = 10) -> np.ndarray:
    """Асимметричное сглаживание по методу наименьших квадратов (Eilers, 2004).

    :param y: значения спектра
    :param lam: сила сглаживания (больше — жёстче базовая линия)
    :param p: асимметрия, доля точек выше базовой линии (0.001-0.05)
    :param n_iter: число итераций перевзвешивания
    :return: оценка базовой линии той же длины, что и ``y``
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 3:
        return np.zeros_like(y)

    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    penalty = lam * (diff.T @ diff)

    weights = np.ones(n)
    baseline = y.copy()
    for _ in range(int(n_iter)):
        weight_matrix = sparse.diags(weights)
        baseline = np.asarray(spsolve(weight_matrix + penalty, weights * y), dtype=float)
        weights = p * (y > baseline) + (1.0 - p) * (y < baseline)
    return baseline


def correct_baseline(data: Any, method: str = "null_point",
                     null_point: Optional[float] = 700.0,
                     lam: float = 1e5, p: float = 0.01, n_iter: int = 10,
                     column: Optional[str] = None) -> DataFrame:
    """Коррекция базовой линии УФ-спектра.

    Методы:

    - ``"null_point"`` — вычитание оптической плотности в точке, где сигнал CDOM
      пренебрежимо мал (обычно 700 нм). Стандарт для CDOM/гуминовых веществ.
    - ``"als"`` — вычитание асимметричной сглаженной базовой линии.
    - ``"als+null_point"`` — сначала нулевая точка, затем ALS (для дрейфа).

    :param data: DataFrame/Series со спектром
    :param method: один из ``"null_point"``, ``"als"``, ``"als+null_point"``
    :param null_point: длина волны нулевой точки, нм (``None`` — не применять)
    :param column: имя столбца (по умолчанию первый)
    :return: новый DataFrame, ``attrs['baseline']`` содержит параметры коррекции
    """
    if method not in {"null_point", "als", "als+null_point"}:
        raise ValueError("method должен быть одним из: null_point, als, als+null_point")

    series = as_series(data, column)
    values = series.to_numpy(dtype=float)
    wavelength = series.index.to_numpy(dtype=float)

    info: Dict[str, Any] = {"method": method}
    if method in {"null_point", "als+null_point"} and null_point is not None:
        offset = float(np.interp(null_point, wavelength, values))
        values = values - offset
        info["null_point"] = float(null_point)
        info["offset"] = offset

    if method in {"als", "als+null_point"}:
        values = values - als_baseline(values, lam=lam, p=p, n_iter=n_iter)
        info["als_lam"] = float(lam)
        info["als_p"] = float(p)

    result = frame_from(values, data, column)
    result.attrs["baseline"] = info
    return result


def apply_baseline(data: DataFrame, method: str = "legacy", **kwargs) -> DataFrame:
    """Единая точка коррекции базовой линии для ридеров.

    :param data: DataFrame со спектром
    :param method: ``"legacy"`` — старое поведение :func:`base_recall_uv`;
        ``"null_point"``, ``"als"``, ``"als+null_point"`` — :func:`correct_baseline`
    :param kwargs: параметры, передаваемые в :func:`correct_baseline`
        (например, ``null_point=700.0``, ``lam=1e5``)
    :return: новый DataFrame с ``attrs['recall'] = True``
    """
    if method == "legacy":
        return base_recall_uv(data)

    result = correct_baseline(data, method=method, **kwargs)
    result.attrs["recall"] = True
    return result

