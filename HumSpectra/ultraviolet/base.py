"""Общие помощники УФ-модуля: приведение данных, метрики, проверка калибровки."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame


def check_recall_flag(data: DataFrame) -> bool:
    """
    :param data: DataFrame, уф спектр
    :return: флаг, опредеяющий, что спектр рекалиброван или нет
    Функция проверяет наличие в метаданных спектра атрибута "recall" и  значение как True.
    Также есть возможность проигноировать проверки, добавив атрибут "debug" и установив значение "True"
    """
    if 'debug' not in data.attrs:
        if not data.attrs['recall']:
            raise ValueError("Спектр должен быть откалиброван")
    else:
        if not data.attrs['debug']:
            if not data.attrs['recall']:
                raise ValueError("Спектр должен быть откалиброван")
    return True


def as_series(data: Any, column: Optional[str] = None) -> pd.Series:
    """Приводит вход к Series с float-индексом длин волн, отсортированным по возрастанию.

    :param data: DataFrame, Series или объект с методом ``astype``
    :param column: имя столбца (по умолчанию первый)
    :return: Series с индексом ``wavelength`` (нм)
    """
    if isinstance(data, pd.Series):
        series = data.astype(float)
    else:
        if not isinstance(data, DataFrame):
            raise TypeError("Ожидается pandas.DataFrame или pandas.Series")
        if len(data.columns) == 0:
            raise ValueError("DataFrame не содержит столбцов с данными")
        name = column if column is not None else data.columns[0]
        series = data[name].astype(float)

    series = series[~series.index.isna()]
    series.index = pd.Index(np.asarray(series.index, dtype=float), name="wavelength")
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="first")]
    return series


def frame_from(values: np.ndarray, template: Any, column: Optional[str] = None) -> DataFrame:
    """Собирает DataFrame с индексом/именем столбца как у шаблона и копирует ``attrs``.

    :param values: новые значения
    :param template: исходный DataFrame или Series
    :param column: имя столбца (по умолчанию как у шаблона)
    :return: DataFrame из одного столбца
    """
    if isinstance(template, pd.Series):
        index = template.index
        name = template.name if template.name is not None else "value"
    else:
        index = template.index
        name = column if column is not None else template.columns[0]

    frame = DataFrame({name: np.asarray(values, dtype=float)}, index=index)
    if isinstance(template, DataFrame):
        frame.attrs = dict(template.attrs)
    return frame


def r2_score(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Коэффициент детерминации ``R²``."""
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def estimate_log_slope(wavelength: np.ndarray, values: np.ndarray,
                       default: float = 0.01) -> float:
    """Грубая оценка наклона ``S`` по линейной регрессии ``ln a(λ)``.

    Используется как начальное приближение для нелинейной подгонки и
    гауссовой декомпозиции.

    :param wavelength: длины волн
    :param values: значения спектра
    :param default: значение, если оценка невозможна или вышла за физические рамки
    :return: оценка ``S``, нм⁻¹
    """
    wavelength = np.asarray(wavelength, dtype=float)
    values = np.asarray(values, dtype=float)
    positive = values > 0
    if positive.sum() < 3:
        return default

    design = np.column_stack([wavelength[positive], np.ones(positive.sum())])
    try:
        coef, *_ = np.linalg.lstsq(design, np.log(values[positive]), rcond=None)
    except np.linalg.LinAlgError:
        return default

    slope = -float(coef[0])
    return slope if 1e-5 < slope < 0.2 else default
