"""Дескрипторы УФ-спектров: отношения, интегралы, SUVA, E2/E3, E4/E6, CDOM.

Перенесено из старого ``HumSpectra.ultraviolet`` без изменения поведения
(кроме исправленных докстрингов).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from .base import check_recall_flag
from .slopes import calc_spectral_slope

def calc_r490_555(data: DataFrame,
                     wave_1: int = 490,
                     wave_2: int = 555,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра % отражения wave 1 деленной на % отражения wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_r412_547(data: DataFrame,
                     wave_1: int = 412,
                     wave_2: int = 547,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра % отражения wave 1 деленной на % отражения wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_r412_670(data: DataFrame,
                     wave_1: int = 412,
                     wave_2: int = 670,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра % отражения wave 1 деленной на % отражения wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_r460_560(data: DataFrame,
                     wave_1: int = 460,
                     wave_2: int = 560,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра % отражения wave 1 деленной на % отражения wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_r280_460(data: DataFrame,
                     wave_1: int = 280,
                     wave_2: int = 460,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра % отражения wave 1 деленной на % отражения wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param


def calc_ratio_descriptor_uv(data: DataFrame,
                     wave_1: int,
                     wave_2: int,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :wave_1/wave_2: значение длины волны в нм (целое число)
    :return: uv_param: float, значение параметра оптической плотности wave 1 деленной на оптическую плотность wave 2
    
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_1 = series.sub(wave_1).abs().idxmin()
    index_2 = series.sub(wave_2).abs().idxmin()
    uv_param = data.loc[index_1] / data.loc[index_2]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_integral_ratio_uv(data: DataFrame,
                      low_wv_left: float,
                      low_wv_right: float,
                      high_wv_left: float,
                      high_wv_right: float,
          debug: bool=True) -> float:

    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    # Предполагаем, что data - это DataFrame с одним столбцом (поглощение)
    # и индексом, представляющим длины волн
    
    # Находим ближайшие индексы для заданных диапазонов
    series = pd.Series(data.index, index=data.index)
    
    index_low_left = series.sub(low_wv_left).abs().idxmin()
    index_low_right = series.sub(low_wv_right).abs().idxmin()
    index_high_left = series.sub(high_wv_left).abs().idxmin()
    index_high_right = series.sub(high_wv_right).abs().idxmin()
    
    # Извлекаем данные для каждого диапазона
    # Используем .iloc для гарантии правильного порядка
    high_data = data.loc[index_high_left:index_high_right]
    low_data = data.loc[index_low_left:index_low_right]
    
    # Если data имеет несколько столбцов, нужно указать конкретный столбец
    # или проинтегрировать каждый столбец отдельно
    if len(data.columns) > 1:
        # Вариант 1: интегрируем первый столбец
        high = np.trapezoid(high_data.iloc[:, 0], x=high_data.index)
        low = np.trapezoid(low_data.iloc[:, 0], x=low_data.index)
    else:
        # Вариант 2: интегрируем единственный столбец
        high = np.trapezoid(high_data.values.flatten(), x=high_data.index)
        low = np.trapezoid(low_data.values.flatten(), x=low_data.index)
    
    # Проверяем деление на ноль
    if low == 0:
        raise ValueError("Знаменатель (интеграл низкого диапазона) равен нулю")
    
    uv_param = float(high / low)

    return uv_param


def calc_ir_2_18(data: DataFrame,
                      low_wv_left: float = 710,
                      low_wv_right: float = 740,
                      high_wv_left: float = 230,
                      high_wv_right: float = 260,
          debug: bool=True) -> float:

    return calc_integral_ratio_uv(data,
                      low_wv_left,
                      low_wv_right,
                      high_wv_left,
                      high_wv_right)

def calc_ir_19_20(data: DataFrame,
                      low_wv_left: float = 770,
                      low_wv_right: float = 800,
                      high_wv_left: float = 740,
                      high_wv_right: float = 770,
          debug: bool=True) -> float:

    return calc_integral_ratio_uv(data,
                      low_wv_left,
                      low_wv_right,
                      high_wv_left,
                      high_wv_right)

def calc_ir_4_5(data: DataFrame,
                      low_wv_left: float = 320,
                      low_wv_right: float = 350,
                      high_wv_left: float = 290,
                      high_wv_right: float = 320,
          debug: bool=True) -> float:

    return calc_integral_ratio_uv(data,
                      low_wv_left,
                      low_wv_right,
                      high_wv_left,
                      high_wv_right)

def calc_ir_7_8(data: DataFrame,
                      low_wv_left: float = 410,
                      low_wv_right: float = 440,
                      high_wv_left: float = 380,
                      high_wv_right: float = 410,
          debug: bool=True) -> float:

    return calc_integral_ratio_uv(data,
                      low_wv_left,
                      low_wv_right,
                      high_wv_left,
                      high_wv_right)

def calc_e2_e3(data: DataFrame,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :return: uv_param: float, значение параметра E2/E3
    Функция проверяет наличие рекалибровки и рассчитывает отношение оптической плотности A250/A365
    (E2/E3 по Peuravuori & Pihlaja, 1997).
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_250 = series.sub(250).abs().idxmin()
    index_365 = series.sub(365).abs().idxmin()
    uv_param = data.loc[index_250] / data.loc[index_365]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_e3_e4(data: DataFrame,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :return: uv_param: float, отношение A365/A465
    Внимание: функция исторически называется ``calc_e3_e4``, но считает A365/A465 —
    это не стандартный E3/E4 (обычно A300/A400) и не E4/E6 (A465/A665).
    Для произвольных длин волн используйте :func:`calc_ratio_descriptor_uv`.
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калsибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_365 = series.sub(365).abs().idxmin()
    index_465 = series.sub(465).abs().idxmin()
    uv_param = data.loc[index_365] / data.loc[index_465]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_e4_e6(data: DataFrame,
          debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :return: uv_param: float, значение параметра E4/E6
    Функция проверяет наличие рекалибровки и рассчитывает отношение оптической плотности при длине волны 465 к 665 нм.
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_465 = series.sub(465).abs().idxmin()
    index_665 = series.sub(665).abs().idxmin()
    uv_param = data.loc[index_465] / data.loc[index_665]
    uv_param = float(uv_param.iloc[0].item())

    return uv_param

def calc_single_density(data: DataFrame,
            wave: int = 254,
            debug: bool=True) -> float:
    """
    :param data: DataFrame, уф спектр
    :param wave: int, длина волны, по которой ищется оптическая плотность
    :return: uv_param: float, значение оптической плотности
    Функция проверяет наличие рекалибровки и рассчитывает оптическую плотность при заданной длине волны
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_wave = series.sub(wave).abs().idxmin()
    uv_param = data.loc[index_wave].iloc[0].item()

    return uv_param

def calc_suva(data: DataFrame,
              debug: bool = False,
              toc: float | None = None) -> float:
    """
    :param data: DataFrame, уф спектр
    :param debug: bool, режим отладки
    :param toc: float | None, значение TOC (если не передано, берется из атрибутов)
    :return: uv_param: float, значение параметра SUVA 254
    Функция проверяет наличие рекалибровки и рассчитывает параметр SUVA 254,
    для функции необходимо значение TOC (из атрибутов или параметра)
    """
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    # Определяем значение TOC
    if toc is None:
        # Если toc не передан, пытаемся взять из атрибутов
        if "TOC" not in data.attrs:
            raise KeyError("В метаданных таблицы должно быть значения содержания органического углерода")
        
        toc_value = data.attrs['TOC']
        
        # Проверяем, что в атрибутах не None
        if toc_value is None:
            raise KeyError("Нет значения органического углерода в атрибутах таблицы")
    else:
        # Используем переданное значение
        toc_value = toc
    
    a_254 = calc_single_density(data, 254)
    uv_param = a_254 / toc_value

    return uv_param

def calc_ag(absorbance_series, path_length_cm=1.0):
    """
    Calculate Napierian absorption coefficient a_g(λ)
    
    Parameters:
    - absorbance_series: pandas Series with wavelengths as index and absorbance values
    - path_length_cm: optical path length in cm (default=1 cm)
    
    Returns:
    - pandas Series with a_g(λ) values in m⁻¹
    """
    path_length_m = path_length_cm / 100  # Convert cm to meters
    ag_values = 2.303 * absorbance_series / path_length_m
    return ag_values

def calc_B1_band(ag_series) -> float:
    """
    Calculate B1' band intensity
    
    Parameters:
    - ag_series: pandas Series with a_g(λ) values
    
    Returns:
    - B1' value in m⁻¹
    """
    # Wavelength ranges for B1 calculation
    wavelengths = [295, 305, 330]
    
    # Check if we have the required wavelengths
    available_wavelengths = ag_series.index
    if not all(wl in available_wavelengths for wl in wavelengths):
        # Interpolate missing wavelengths
        ag_295 = np.interp(295, available_wavelengths, ag_series.values)
        ag_305 = np.interp(305, available_wavelengths, ag_series.values)
        ag_330 = np.interp(330, available_wavelengths, ag_series.values)
    else:
        ag_295 = ag_series.loc[295]
        ag_305 = ag_series.loc[305]
        ag_330 = ag_series.loc[330]
    
    # Calculate exponential slope between 295-330 nm
    slope_295_330 = (np.log(ag_330) - np.log(ag_295)) / (330 - 295)
    
    # Calculate expected ag(305) from exponential fit
    ag_305_expected = ag_295 * np.exp(slope_295_330 * (305 - 295))
    
    # B1' = measured ag(305) - expected ag(305) from exponential fit
    B1_prime = ag_305 - ag_305_expected
    
    return B1_prime

def calc_B2_band(ag_series) -> float:
    """
    Calculate B2' band intensity
    
    Parameters:
    - ag_series: pandas Series with a_g(λ) values
    
    Returns:
    - B2' value in m⁻¹
    """
    # Wavelength ranges for B2 calculation
    wavelengths = [380, 410, 443]
    
    # Check if we have the required wavelengths
    available_wavelengths = ag_series.index
    if not all(wl in available_wavelengths for wl in wavelengths):
        # Interpolate missing wavelengths
        ag_380 = np.interp(380, available_wavelengths, ag_series.values)
        ag_410 = np.interp(410, available_wavelengths, ag_series.values)
        ag_443 = np.interp(443, available_wavelengths, ag_series.values)
    else:
        ag_380 = ag_series.loc[380]
        ag_410 = ag_series.loc[410]
        ag_443 = ag_series.loc[443]
    
    # Calculate exponential slope between 380-443 nm
    slope_380_443 = (np.log(ag_443) - np.log(ag_380)) / (443 - 380)
    
    # Calculate expected ag(410) from exponential fit
    ag_410_expected = ag_380 * np.exp(slope_380_443 * (410 - 380))
    
    # B2' = measured ag(410) - expected ag(410) from exponential fit
    B2_prime = ag_410 - ag_410_expected
    
    return B2_prime

def calc_cdom_descriptors(absorbance_df, path_length_cm=1.0, doc_concentration=None):
    """
    Calculate all CDOM spectral descriptors from absorbance data
    
    Parameters:
    - absorbance_df: DataFrame with one column of absorbance values and wavelength index
    - path_length_cm: optical path length in cm
    - doc_concentration: DOC concentration for normalized parameters (optional)
    
    Returns:
    - Dictionary with all spectral descriptors
    """
    
    # Get the absorbance series (assuming single column)
    absorbance_series = absorbance_df.iloc[:, 0]
    
    # Calculate a_g(λ) series
    ag_series = calc_ag(absorbance_series, path_length_cm)
    
    # Calculate specific a_g values at key wavelengths
    ag_275 = np.interp(275, ag_series.index, ag_series.values) if 275 not in ag_series.index else ag_series.loc[275]
    ag_380 = np.interp(380, ag_series.index, ag_series.values) if 380 not in ag_series.index else ag_series.loc[380]
    
    # Calculate spectral slopes
    S_275_295 = calc_spectral_slope(ag_series, 275, 295)
    S_380_443 = calc_spectral_slope(ag_series, 380, 443)
    
    # Calculate B bands
    B1_prime = calc_B1_band(ag_series)
    B2_prime = calc_B2_band(ag_series)
    
    # Compile results
    descriptors = {
        'ag_275': ag_275,           # m⁻¹
        'ag_380': ag_380,           # m⁻¹
        'S_275_295': S_275_295,     # nm⁻¹
        'S_380_443': S_380_443,     # nm⁻¹
        'B1_prime': B1_prime,       # m⁻¹
        'B2_prime': B2_prime        # m⁻¹
    }
    
    # Add DOC-normalized values if DOC concentration is provided
    if doc_concentration is not None and doc_concentration > 0:
        descriptors['ag_275_DOC'] = ag_275 / doc_concentration  # L·μmol⁻¹·m⁻¹
        descriptors['ag_380_DOC'] = ag_380 / doc_concentration  # L·μmol⁻¹·m⁻¹
        descriptors['B1_prime_DOC'] = B1_prime / doc_concentration  # L·μmol⁻¹·m⁻¹
        descriptors['B2_prime_DOC'] = B2_prime / doc_concentration  # L·μmol⁻¹·m⁻¹
    
    return descriptors

def calc_differential_absorption_spectrum(ag_series, doc_concentration, reference_ag, reference_doc):
    """
    Отношение DOC-нормированных a_g образца и эталона (историческое поведение).

    .. deprecated::
        Функция возвращает **отношение**, а не дифференциальный спектр ΔA.
        Для настоящей DAS используйте
        :func:`HumSpectra.ultraviolet.differential_absorbance`.

    Parameters:
    - ag_series: a_g(λ) values for sample
    - doc_concentration: DOC concentration for sample
    - reference_ag: a_g(λ) values for reference
    - reference_doc: DOC concentration for reference

    Returns:
    - отношение (a_g/DOC)_sample / (a_g/DOC)_reference
    """
    return (ag_series / doc_concentration) / (reference_ag / reference_doc)

