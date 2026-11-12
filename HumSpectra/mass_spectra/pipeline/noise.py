"""
Шум профильного FT-ICR спектра и связь порога по перцентилю с отношением сигнал/шум.

Уровень шума — медиана интенсивностей точек профиля после итеративного σ-клиппинга
(точки сигнала отбрасываются, остаётся шумовой фон). Шум FT-ICR растёт с m/z
(в наших сериях примерно вдвое от m/z 200 к 1000), поэтому для порога пиков
используется локальный шум, оценённый в окнах по m/z.
"""
from typing import Optional, Tuple

import numpy as np

H_DEFECT = 1.007825 - 1.0
O_DEFECT = 15.994915 - 16.0


def robust_noise(intensity: np.ndarray, n_sigma: float = 3.0, iters: int = 20) -> Tuple[float, float, int]:
    """
    Медиана и σ (1.4826·MAD) шумового фона с итеративным σ-клиппингом.

    Parameters
    ----------
    intensity: np.ndarray
        Интенсивности точек профиля (нулевые точки не учитываются)
    n_sigma: float
        Optional. Default 3. Точки выше медиана + n_sigma·σ отбрасываются на каждой итерации

    Return
    ------
    (медиана шума, σ шума, число оставшихся точек); (nan, nan, 0), если точек меньше 50
    """
    x = np.asarray(intensity, float)
    x = x[x > 0]
    if len(x) < 50:
        return np.nan, np.nan, 0
    for _ in range(iters):
        med = np.median(x)
        sig = 1.4826 * np.median(np.abs(x - med))
        if sig <= 0:
            break
        keep = x <= med + n_sigma * sig
        if keep.all():
            break
        x = x[keep]
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med))), len(x)


def local_noise(mz: np.ndarray, intensity: np.ndarray, window: float = 50.0,
                min_points: int = 2000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Локальный шум: robust_noise в окнах шириной window Да, линейно интерполированный по m/z.

    Return
    ------
    (шум в каждой точке mz, центры окон, шум в окнах)
    """
    mz = np.asarray(mz, float)
    intensity = np.asarray(intensity, float)
    edges = np.arange(np.floor(mz.min() / window) * window, mz.max() + window, window)
    centers, values = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (mz >= a) & (mz < b)
        if sel.sum() >= min_points:
            med, _, _ = robust_noise(intensity[sel])
            if np.isfinite(med) and med > 0:
                centers.append((a + b) / 2)
                values.append(med)
    if not centers:
        med, _, _ = robust_noise(intensity)
        return np.full(len(mz), med), np.array([mz.mean()]), np.array([med])
    centers, values = np.array(centers), np.array(values)
    return np.interp(mz, centers, values), centers, values


def mass_defect_gap_mask(mz: np.ndarray, hc_max: float = 2.2, oc_min: float = 0.0,
                         hc_min: float = 0.2, oc_max: float = 1.2, margin: float = 0.03,
                         min_width: float = 0.15) -> np.ndarray:
    """
    Точки в «пустых» областях дефекта масс, где не бывает однозарядных ионов CHO(NS).

    Дефект массы формулы растёт пропорционально массе: d ≈ m·k(H/C, O/C). Допустимый дефект
    при массе m — [m·k_lo − margin, m·k_hi + margin], где k_hi — самые насыщенные ионы
    (hc_max, oc_min), k_lo — самые окисленные (hc_min, oc_max). Всё вне этого интервала
    (по модулю 1 Да) — пустая зона. При m/z выше ~550 зона закрывается.
    """
    mz = np.asarray(mz, float)

    def k(hc, oc):
        return (hc * H_DEFECT + oc * O_DEFECT) / (12 + hc * 1.007825 + oc * 15.994915)

    d_lo = mz * k(hc_min, oc_max) - margin
    d_hi = mz * k(hc_max, oc_min) + margin
    allowed = d_hi - d_lo
    pos = np.mod(mz - d_lo, 1.0)
    return (pos > allowed) & (1.0 - allowed >= min_width)


def gap_noise(mz: np.ndarray, intensity: np.ndarray, **gap_kwargs) -> Tuple[float, float, int]:
    """Шум по пустым зонам дефекта масс (robust_noise по точкам mass_defect_gap_mask)."""
    m = mass_defect_gap_mask(mz, **gap_kwargs)
    if m.sum() < 50:
        return np.nan, np.nan, 0
    return robust_noise(np.asarray(intensity)[m])


def percentile_threshold(intensity: np.ndarray, percentile: float) -> float:
    """Порог по перцентилю ровно как в raw_data_process.extract_mass_list (все точки, включая нули)."""
    return float(np.percentile(np.asarray(intensity, float), percentile))


def percentile_to_sn(intensity: np.ndarray, percentile: float, noise: float) -> float:
    """S/N порога, заданного перцентилем: порог / медиана шума."""
    return percentile_threshold(intensity, percentile) / noise


def sn_to_percentile(intensity: np.ndarray, sn: float, noise: float) -> float:
    """
    Перцентиль, при котором np.percentile (как в extract_mass_list) даёт наименьшую точку
    не ниже sn·noise: ранг k = число точек ниже порога, перцентиль = 100·k/(n − 1).
    """
    s = np.sort(np.asarray(intensity, float))
    k = int(np.searchsorted(s, sn * noise, side="left"))
    return 100.0 * k / (len(s) - 1)
