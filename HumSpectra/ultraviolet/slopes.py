"""Наклоны УФ-спектров: лог-линейный (legacy) и нелинейный (P0) с доверительным интервалом."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy import optimize

from .base import as_series, check_recall_flag, estimate_log_slope, r2_score

def calc_lambda_UV(data: DataFrame,
                       short_wave: int = 450,
                       long_wave: int = 550,
                       debug: bool = True) -> float:
    
    if not debug:
        if not check_recall_flag(data):
            raise ValueError("Ошибка проверки статуса калибровки")
    
    series = pd.Series(data.index, index=data.index)
    index_short = series.sub(short_wave).abs().idxmin()
    index_long = series.sub(long_wave).abs().idxmin()
    
    # Исправление: берем интенсивность, а не длины волн
    wavelengths = data.loc[index_short:index_long].index.to_numpy()
    intensities = data.loc[index_short:index_long][data.columns[0]].to_numpy()
    
    # Правильная аппроксимация: ln(интенсивность) ~ длина волны
    p, *rest = np.polyfit(wavelengths, np.log(intensities), 1, full=True)
    a, b = p
    uv_param = 1 / abs(a)

    return uv_param

def calc_spectral_slope(ag_series, lambda1, lambda2) -> float:
    """
    Calculate spectral slope S between two wavelengths
    
    Parameters:
    - ag_series: pandas Series with a_g(λ) values
    - lambda1, lambda2: wavelength range in nm
    
    Returns:
    - spectral slope S in nm⁻¹
    """
    if lambda1 not in ag_series.index or lambda2 not in ag_series.index:
        # Interpolate if exact wavelengths not present
        ag1 = np.interp(lambda1, ag_series.index, ag_series.values)
        ag2 = np.interp(lambda2, ag_series.index, ag_series.values)
    else:
        ag1 = ag_series.loc[lambda1]
        ag2 = ag_series.loc[lambda2]
    
    if ag1 <= 0 or ag2 <= 0:
        return np.nan
    
    S = - (np.log(ag1) - np.log(ag2)) / (lambda1 - lambda2)
    return S

def _exp_model(wavelength: np.ndarray, a0: float, slope: float, offset: float,
               l_ref: float) -> np.ndarray:
    """a(λ) = a0·exp(−S·(λ−λ0)) + K."""
    return a0 * np.exp(-slope * (wavelength - l_ref)) + offset


def fit_exponential_slope(data: Any, wl_min: float = 275.0, wl_max: float = 295.0,
                          l_ref: float = 350.0, with_offset: Optional[bool] = None,
                          n_boot: int = 0, ci: float = 0.95,
                          column: Optional[str] = None,
                          random_state: int = 0) -> Dict[str, Any]:
    """Нелинейная подгонка наклона ``S`` в модели a(λ) = a0·exp(−S(λ−λ0)) + K.

    В отличие от двухточечного :func:`HumSpectra.ultraviolet.calc_spectral_slope`
    использует все точки диапазона, допускает ненулевой сдвиг ``K`` и возвращает
    стандартную ошибку и (опционально) бутстреп-доверительный интервал.

    Внимание: на узком диапазоне (20–50 нм) ``S`` и ``K`` плохо различимы,
    поэтому по умолчанию ``K`` подгоняется только при ширине диапазона
    ``>= 80 нм``. Для ``S275-295`` и ``S350-400`` используется лог-линейная
    модель (``with_offset=False``), как в Helms et al. (2008).

    :param data: DataFrame/Series со спектром (a_g или оптическая плотность)
    :param wl_min: начало диапазона, нм
    :param wl_max: конец диапазона, нм
    :param l_ref: опорная длина волны, нм
    :param with_offset: подгонять ли аддитивный сдвиг ``K`` (``None`` — авто)
    :param n_boot: число бутстреп-итераций (0 — не считать)
    :param ci: уровень доверительного интервала
    :param column: имя столбца (по умолчанию первый)
    :param random_state: генератор для бутстрепа
    :return: словарь с ключами ``S``, ``S_stderr``, ``S_ci``, ``a0``, ``K``,
        ``r2``, ``rmse``, ``n``, ``with_offset``, ``wl_min``, ``wl_max``, ``l_ref``
    """
    series = as_series(data, column)
    wavelength_all = series.index.to_numpy(dtype=float)
    values_all = series.to_numpy(dtype=float)

    if with_offset is None:
        with_offset = (wl_max - wl_min) >= 80.0

    mask = (wavelength_all >= wl_min) & (wavelength_all <= wl_max) & np.isfinite(values_all)
    wavelength = wavelength_all[mask]
    values = values_all[mask]
    if wavelength.size < 5:
        raise ValueError(f"В диапазоне {wl_min}-{wl_max} нм меньше 5 точек")

    slope0 = estimate_log_slope(wavelength, values)
    a0_0 = float(max(values.max(), 1e-12))

    if with_offset:
        def model(w: np.ndarray, a0: float, s: float, k: float) -> np.ndarray:
            return _exp_model(w, a0, s, k, l_ref)
        p0 = [a0_0, slope0, float(values.min())]
        bounds = ([0.0, 1e-6, -np.inf], [np.inf, 0.2, np.inf])
    else:
        def model(w: np.ndarray, a0: float, s: float) -> np.ndarray:
            return _exp_model(w, a0, s, 0.0, l_ref)
        p0 = [a0_0, slope0]
        bounds = ([0.0, 1e-6], [np.inf, 0.2])

    try:
        popt, pcov = optimize.curve_fit(
            model, wavelength, values, p0=p0, bounds=bounds, maxfev=20000,
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Не удалось подогнать экспоненту: {exc}") from exc

    fitted = model(wavelength, *popt)
    residuals = values - fitted
    stderr = float(np.sqrt(np.abs(np.diag(pcov))[1])) if pcov is not None else float("nan")

    result: Dict[str, Any] = {
        "S": float(popt[1]),
        "S_stderr": stderr,
        "S_ci": None,
        "a0": float(popt[0]),
        "K": float(popt[2]) if with_offset else 0.0,
        "r2": r2_score(values, fitted),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "n": int(wavelength.size),
        "with_offset": bool(with_offset),
        "wl_min": float(wl_min),
        "wl_max": float(wl_max),
        "l_ref": float(l_ref),
    }

    if n_boot and n_boot > 0:
        rng = np.random.default_rng(random_state)
        estimates = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            sample = fitted + rng.choice(residuals, size=residuals.size, replace=True)
            try:
                boot, _ = optimize.curve_fit(
                    model, wavelength, sample, p0=popt, bounds=bounds, maxfev=20000,
                )
                estimates[i] = boot[1]
            except (RuntimeError, ValueError):
                estimates[i] = np.nan
        estimates = estimates[np.isfinite(estimates)]
        if estimates.size:
            alpha = (1.0 - ci) / 2.0
            result["S_ci"] = (float(np.quantile(estimates, alpha)),
                              float(np.quantile(estimates, 1.0 - alpha)))
            result["S_boot_std"] = float(np.std(estimates, ddof=1))

    return result


def calc_slope_ratio(data: Any, wl_short: Tuple[float, float] = (275.0, 295.0),
                     wl_long: Tuple[float, float] = (350.0, 400.0),
                     l_ref: float = 350.0, n_boot: int = 0,
                     column: Optional[str] = None) -> Dict[str, Any]:
    """Slope ratio ``SR = S275-295 / S350-400`` (Helms et al., 2008) и кривизна.

    Оба наклона считаются по лог-линейной модели (``with_offset=False``):
    на диапазонах 20–50 нм аддитивный сдвиг не идентифицируется.

    Дополнительно возвращает ``curvature = S350-400 − S275-295`` — спектральную
    кривизну в смысле Loiselle et al. (2009).

    :return: словарь ``SR``, ``S_short``, ``S_long``, ``curvature`` и детали подгонок
    """
    short = fit_exponential_slope(data, wl_short[0], wl_short[1], l_ref=l_ref,
                                  n_boot=n_boot, column=column)
    long = fit_exponential_slope(data, wl_long[0], wl_long[1], l_ref=l_ref,
                                 n_boot=n_boot, column=column)
    sr = short["S"] / long["S"] if long["S"] != 0 else float("nan")
    return {
        "SR": float(sr),
        "S_short": short["S"],
        "S_long": long["S"],
        "curvature": float(long["S"] - short["S"]),
        "fit_short": short,
        "fit_long": long,
    }


# ---------------------------------------------------------------------------
# 3. Гауссова декомпозиция
# ---------------------------------------------------------------------------

