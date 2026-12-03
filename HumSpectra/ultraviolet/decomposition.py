"""Гауссова декомпозиция УФ-спектров (экспонента + N гауссовых полос)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy import optimize, signal

from .base import as_series, estimate_log_slope, r2_score

def _gaussian_model(wavelength: np.ndarray, params: np.ndarray, l_ref: float) -> np.ndarray:
    a0, slope, offset = params[:3]
    values = a0 * np.exp(-slope * (wavelength - l_ref)) + offset
    for i in range(3, len(params), 3):
        amplitude, center, sigma = params[i:i + 3]
        values = values + amplitude * np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)
    return values


def _pack(a0: float, slope: float, offset: float,
          components: Sequence[Tuple[float, float, float]]) -> np.ndarray:
    packed: List[float] = [a0, slope, offset]
    for amplitude, center, sigma in components:
        packed.extend([amplitude, center, sigma])
    return np.asarray(packed, dtype=float)


def _fit_components(wavelength: np.ndarray, values: np.ndarray, n_components: int,
                    l_ref: float, start: np.ndarray,
                    bounds: Tuple[np.ndarray, np.ndarray],
                    max_sigma: float) -> Tuple[np.ndarray, float]:
    """Подгонка модели с фиксированным числом гауссовых компонент."""
    p0 = start.copy()
    existing = (len(p0) - 3) // 3
    if existing > n_components:
        p0 = p0[:3 + 3 * n_components]
        existing = n_components
    n_new = n_components - existing

    lower, upper = bounds
    if n_new > 0:
        # Инициализация новых компонент по остаткам текущей модели.
        residual = values - _gaussian_model(wavelength, p0, l_ref)
        residual = np.maximum(residual, 0.0)
        peaks, properties = signal.find_peaks(
            residual, distance=max(5, wavelength.size // 50),
            prominence=0.05 * residual.max() if residual.max() > 0 else None,
        )
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(residual))])
            heights = np.array([residual.max()])
        else:
            heights = properties.get("peak_heights", residual[peaks])
        order = np.argsort(-heights)
        chosen = peaks[order][:n_new]
        for peak in chosen:
            amplitude = float(max(residual[peak], 1e-6))
            center = float(np.clip(wavelength[peak], wavelength.min() + 1e-6,
                                   wavelength.max() - 1e-6))
            p0 = np.concatenate([p0, [amplitude, center, min(20.0, 0.8 * max_sigma)]])

    n_total = (len(p0) - 3) // 3
    lower = np.concatenate([lower, np.tile([0.0, wavelength.min(), 4.0], n_total)])
    upper = np.concatenate([upper, np.tile(
        [float(values.max()), wavelength.max(), max_sigma], n_total)])

    result = optimize.least_squares(
        lambda params: _gaussian_model(wavelength, params, l_ref) - values,
        p0, bounds=(lower, upper), max_nfev=50000, x_scale="jac",
    )
    rss = float(np.sum(result.fun ** 2))
    return result.x, rss


def gaussian_decomposition(data: Any, wl_min: float = 240.0, wl_max: float = 700.0,
                           max_components: int = 3, l_ref: float = 350.0,
                           column: Optional[str] = None) -> Dict[str, Any]:
    """Гауссова декомпозиция спектра: экспонента + N гауссовых полос.

    Модель (Massicotte & Markager, 2016)::

        a(λ) = a0·exp(−S·(λ−λ0)) + Σ φ_i·exp(−(λ−μ_i)²/(2σ_i²)) + K

    Число компонент выбирается по BIC в диапазоне 0..``max_components``.

    :param data: DataFrame/Series со спектром
    :param wl_min: начало подгонки, нм
    :param wl_max: конец подгонки, нм
    :param max_components: максимум гауссовых полос
    :param l_ref: опорная длина волны, нм
    :return: словарь ``S``, ``a0``, ``K``, ``components`` (DataFrame), ``r2``,
        ``bic``, ``n_components``, ``fit`` (Series), ``residual`` (Series)
    """
    series = as_series(data, column)
    wavelength_all = series.index.to_numpy(dtype=float)
    values_all = series.to_numpy(dtype=float)

    mask = (wavelength_all >= wl_min) & (wavelength_all <= wl_max) & np.isfinite(values_all)
    wavelength = wavelength_all[mask]
    values = values_all[mask]
    if wavelength.size < 10:
        raise ValueError(f"В диапазоне {wl_min}-{wl_max} нм меньше 10 точек")

    max_sigma = max(5.0, 0.35 * (wl_max - wl_min))

    slope0 = estimate_log_slope(wavelength, values)
    a0_0 = float(max(values.max(), 1e-12))
    offset0 = 0.0

    base_lower = np.array([0.0, 1e-6, 0.0], dtype=float)
    base_upper = np.array([np.inf, 0.2, float(values.max()) + 1e-12], dtype=float)
    start = _pack(a0_0, slope0, offset0, ())

    best: Optional[Dict[str, Any]] = None
    current = start
    for n_components in range(0, max_components + 1):
        try:
            params, rss = _fit_components(
                wavelength, values, n_components, l_ref, current,
                (base_lower.copy(), base_upper.copy()), max_sigma,
            )
        except Exception:
            break
        current = params
        k = len(params)
        # Нижний предел RSS защищает BIC от «нулевого» остатка на безошумных данных.
        rss_floor = 1e-10 * float(np.sum(values ** 2)) + 1e-30
        bic = (wavelength.size * np.log(max(rss, rss_floor) / wavelength.size)
               + k * np.log(wavelength.size))
        fitted = _gaussian_model(wavelength, params, l_ref)
        candidate = {
            "S": float(params[1]),
            "a0": float(params[0]),
            "K": float(params[2]),
            "n_components": n_components,
            "bic": float(bic),
            "r2": r2_score(values, fitted),
            "rmse": float(np.sqrt(rss / wavelength.size)),
            "params": params,
            "fit_values": fitted,
        }
        if best is None or bic < best["bic"]:
            best = candidate

    if best is None:
        raise ValueError("Не удалось подогнать гауссову декомпозицию")

    params = best.pop("params")
    fitted = best.pop("fit_values")
    rows = []
    for i in range(3, len(params), 3):
        amplitude, center, sigma = params[i:i + 3]
        rows.append({
            "amplitude": float(amplitude),
            "center_nm": float(center),
            "sigma_nm": float(sigma),
            "area": float(amplitude * sigma * np.sqrt(2.0 * np.pi)),
        })
    best["components"] = DataFrame(rows)
    best["fit"] = pd.Series(fitted, index=pd.Index(wavelength, name="wavelength"))
    best["residual"] = pd.Series(values - fitted, index=pd.Index(wavelength, name="wavelength"))
    return best


# ---------------------------------------------------------------------------
# 4. Дифференциальная абсорбция
# ---------------------------------------------------------------------------

