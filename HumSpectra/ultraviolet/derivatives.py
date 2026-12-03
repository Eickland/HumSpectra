"""Производные УФ-спектров по Савицкому-Голею."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pandas import DataFrame
from scipy import signal

from .base import as_series, frame_from

def derivative_spectrum(data: Any, order: int = 1, window_length: int = 11,
                        polyorder: int = 3, normalize: bool = False,
                        column: Optional[str] = None) -> DataFrame:
    """Производная спектра по Савицкому-Голею.

    :param data: DataFrame/Series со спектром
    :param order: порядок производной (1-4)
    :param window_length: длина окна (нечётная, больше ``polyorder``)
    :param polyorder: степень полинома
    :param normalize: нормировать результат на максимум модуля
    :return: DataFrame с производной, имя столбца ``d{order}A/dλ^{order}``
    """
    if order < 1:
        raise ValueError("order должен быть >= 1")
    if window_length % 2 == 0:
        raise ValueError("window_length должен быть нечётным")
    if window_length <= polyorder:
        raise ValueError("window_length должен быть больше polyorder")

    series = as_series(data, column)
    wavelength = series.index.to_numpy(dtype=float)
    if wavelength.size < window_length:
        raise ValueError("Точек меньше, чем длина окна")

    delta = float(np.median(np.diff(wavelength)))
    values = signal.savgol_filter(
        series.to_numpy(dtype=float), window_length, polyorder,
        deriv=order, delta=delta, mode="interp",
    )
    if normalize and np.max(np.abs(values)) > 0:
        values = values / np.max(np.abs(values))

    name = f"d{order}A"
    result = frame_from(values, data, column)
    result.columns = [name]
    return result
