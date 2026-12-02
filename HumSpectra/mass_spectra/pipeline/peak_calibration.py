"""
Калибровка шкалы масс по пикам самого спектра (внутренние калибранты CHO, подтверждённые 13C).

1. Грубая модель err = a + b·(m − 400)/100 (ppm): преобразование Хафа по сильным пикам и формулам CHO;
   |a| <= max_shift_ppm, |b| <= max_slope.
2. Калибранты — пики S/N >= calib_sn, у которых ближайшая формула CHO лежит в окне 2 → 1.2 → 0.8 → 0.6 ppm
   от текущей модели и есть изотополог 13C с правдоподобной интенсивностью (там, где он должен быть виден).
3. Модель ошибки — calibration._fit_error_model (как в etalon_error): робастный LOWESS-тренд и, если это
   уменьшает ошибку на отложенных калибрантах (5-кратная перекрёстная проверка), две гармоники по 1/m
   с периодом прибора и амплитудой, меняющейся с массой. Вне диапазона калибрантов поправка не экстраполируется.
4. Точность спектра — σ (1.4826·MAD) ошибок сильных пиков с подтверждённым 13C; окно приписывания = 3σ в пределах [0.5, 1.0] ppm.
"""
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .error_model import (
    cv_error_model as _cv_error_model,
    find_period as _find_period,
    fit_error_model as _fit_error_model,
)
from .library import C13_ABUNDANCE, C13_DELTA, nearest


def isotope13_consistent(mz: np.ndarray, intensity: np.ndarray, carbons: np.ndarray, noise: np.ndarray,
                         all_mz_sorted: np.ndarray, all_int_sorted: np.ndarray,
                         visible_sn: float = 8.0, ppm: float = 1.5, ratio_range=(0.5, 2.0)) -> np.ndarray:
    """
    Согласие формулы с изотопом 13C. Если пик 13C должен быть виден (0.0107·C·I >= visible_sn·шум), он обязан
    найтись на +1.00336 Да (±ppm) с отношением интенсивностей в ratio_range от ожидаемого; иначе проверка пропускается.
    Разность масс не зависит от калибровки, поэтому проверка работает и до неё.
    """
    exp = C13_ABUNDANCE * np.asarray(carbons, float)
    j, e = nearest(all_mz_sorted, np.asarray(mz) + C13_DELTA)
    found = np.abs(e) <= ppm
    ratio = np.where(found, all_int_sorted[j] / np.asarray(intensity), 0.0)
    visible = exp * np.asarray(intensity) >= visible_sn * np.asarray(noise)
    good = found & (ratio >= ratio_range[0] * exp) & (ratio <= ratio_range[1] * exp)
    return np.where(visible, good, True)


def _coarse_hough(x: np.ndarray, ref: np.ndarray, max_shift: float, max_slope: float,
                  slope_step: float = 0.1, bin_ppm: float = 0.25) -> Tuple[float, float, int]:
    """Прямая err = a + b·(m − 400)/100, на которой лежит больше всего пиков (каждый пик голосует раз в ячейке)."""
    xs = (x - 400.0) / 100.0
    span = max_shift + max_slope * np.abs(xs).max()
    lo = np.searchsorted(ref, x * (1 - span * 1e-6))
    hi = np.searchsorted(ref, x * (1 + span * 1e-6))
    cnt = hi - lo
    pk = np.repeat(np.arange(len(x)), cnt)
    rf = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    err = (x[pk] - ref[rf]) / ref[rf] * 1e6
    nb = int(round(2 * max_shift / bin_ppm))
    best = (0, 0.0, 0.0)
    for b in np.arange(-max_slope, max_slope + slope_step / 2, slope_step):
        a = err - b * xs[pk]
        ins = np.abs(a) < max_shift
        if not ins.any():
            continue
        bins = np.clip(np.floor((a[ins] + max_shift) / bin_ppm).astype(int), 0, nb - 1)
        key = np.unique(pk[ins] * nb + bins)
        votes = np.convolve(np.bincount(key % nb, minlength=nb), [1, 1, 1], "same")
        k = int(np.argmax(votes))
        if votes[k] > best[0]:
            best = (int(votes[k]), -max_shift + (k + 0.5) * bin_ppm, float(b))
    return best[1], best[2], best[0]


def calibrate_peaks(peaks: pd.DataFrame, cho: pd.DataFrame, calib_sn: float = 10.0, n_strong: int = 1500,
                    max_shift_ppm: float = 5.0, max_slope: float = 2.0, periodic: bool = True,
                    period_range: Tuple[float, float] = (1.40e-5, 1.48e-5),
                    tolerances=(2.0, 1.2, 0.8, 0.6), min_calibrants: int = 30) -> Tuple[Callable, Optional[Dict]]:
    """
    Модель ошибки масс спектра по его собственным пикам.

    Parameters
    ----------
    peaks: pd.DataFrame
        Результат peaks.pick_peaks (mz, intensity, noise, SN)
    cho: pd.DataFrame
        Формулы CHO (library.cho_subset): колонки mz, C
    periodic: bool
        Optional. Default True. Проверять периодическую ошибку по 1/m (период ищется в period_range)

    Return
    ------
    (model, report): model(m) — ошибка в ppm (измерено − теория) при m/z m; исправленная масса m / (1 + model(m)·1e-6).
    report — dict (n, mz_min, mz_max, rms, mad, coarse_a, coarse_b, trend_frac, period, cv, corr_*); None, если калибрантов мало
    (тогда model ≡ грубая прямая или 0).
    """
    pm, pI, pn = (peaks[c].to_numpy(float) for c in ("mz", "intensity", "noise"))
    sn = pI / pn
    cm, cc = cho["mz"].to_numpy(float), cho["C"].to_numpy(float)
    order = np.argsort(-pI)
    strong = order[sn[order] >= calib_sn][:n_strong]
    if len(strong) < min_calibrants:
        return (lambda m: np.zeros_like(np.asarray(m, float))), None
    a0, b0, votes = _coarse_hough(pm[strong], cm, max_shift_ppm, max_slope)
    model = lambda m, a=a0, b=b0: a + b * (np.asarray(m, float) - 400.0) / 100.0
    srt = np.argsort(pm)
    ms, Is = pm[srt], pI[srt]
    use = order[sn[order] >= calib_sn][:4000]
    X = pm[use]
    report, per, frac, cv = None, None, 0.35, {}
    for it, tol in enumerate(tolerances):
        j, e = nearest(cm, X / (1 + model(X) * 1e-6))
        ok = (np.abs(e) <= tol) & isotope13_consistent(X, pI[use], cc[j], pn[use], ms, Is)
        if ok.sum() < min_calibrants:
            break
        xx = X[ok]
        yy = (X[ok] - cm[j[ok]]) / cm[j[ok]] * 1e6
        if it == 1:
            frac, per = 0.35, None
            if periodic:
                tr0, _ = _fit_error_model(xx, yy, 0.35, None, 2, 50.0, iters=2)
                s_ = np.argsort(xx)
                P0, _ = _find_period(xx[s_], (yy - tr0(xx))[s_], period_range, n=800)
                scores = {(f, p): _cv_error_model(xx, yy, f, p, 2, 50.0) for f in (0.25, 0.5) for p in (None, P0)}
                frac, per = min(scores, key=scores.get)
                f_np = min((k for k in scores if k[1] is None), key=scores.get)
                if per is not None and scores[(frac, per)] > 0.95 * scores[f_np]:
                    frac, per = f_np
                cv = {f"{k[0]}/{'P' if k[1] else '-'}": round(v, 4) for k, v in scores.items()}
        em, w = _fit_error_model(xx, yy, frac, per if it >= 1 else None, 2, 50.0)
        model = em
        r = yy - em(xx)
        keep = w > 0
        report = dict(n=int(keep.sum()), mz_min=float(xx.min()), mz_max=float(xx.max()),
                      rms=float(np.sqrt(np.mean(r[keep] ** 2))), mad=float(1.4826 * np.median(np.abs(r[keep]))),
                      coarse_a=float(a0), coarse_b=float(b0), coarse_votes=votes, trend_frac=frac,
                      period=None if per is None else float(per), cv=cv,
                      corr_at_min=float(np.ravel(em(np.array([xx.min()])))[0]),
                      corr_at_max=float(np.ravel(em(np.array([xx.max()])))[0]),
                      corr_median=float(np.median(em(xx))))
    return model, report


def mass_accuracy(peaks: pd.DataFrame, mz_cal: np.ndarray, cho: pd.DataFrame, sn_min: float = 20.0,
                  window_ppm: float = 2.0, min_n: int = 30) -> Tuple[float, int]:
    """σ (1.4826·MAD) ошибок сильных пиков с CHO-формулой в ±window_ppm и подтверждённым 13C; (nan, n), если пиков мало."""
    pm, pI, pn = (peaks[c].to_numpy(float) for c in ("mz", "intensity", "noise"))
    s = np.where(pI / pn >= sn_min)[0]
    if len(s) == 0:
        return np.nan, 0
    j, e = nearest(cho["mz"].to_numpy(float), np.asarray(mz_cal)[s])
    srt = np.argsort(pm)
    ok = (np.abs(e) <= window_ppm) & isotope13_consistent(pm[s], pI[s], cho["C"].to_numpy(float)[j], pn[s], pm[srt], pI[srt])
    if ok.sum() < min_n:
        return np.nan, int(ok.sum())
    return float(1.4826 * np.median(np.abs(e[ok] - np.median(e[ok])))), int(ok.sum())


def offset_calibration(peaks: pd.DataFrame, ref_mz_raw: np.ndarray, ref_model: Callable,
                       window_ppm: float = 5.0) -> Tuple[Callable, Dict]:
    """
    Калибровка спектра без своих калибрантов (бланк растворителя) по пробе того же дня:
    поправка пробы + сдвиг, найденный как мода разностей масс общих пиков (сырые массы).
    """
    pm = peaks["mz"].to_numpy(float)
    _, e = nearest(np.sort(np.asarray(ref_mz_raw, float)), pm)
    near = np.abs(e) < window_ppm
    h, ed = np.histogram(e[near], bins=np.arange(-window_ppm, window_ppm + 0.01, 0.1))
    k = int(np.argmax(np.convolve(h, [1, 1, 1], "same")))
    c0 = ed[k] + 0.05
    sel = near & (np.abs(e - c0) < 0.5)
    off = float(np.median(e[sel])) if sel.sum() else 0.0
    model = lambda m, f=ref_model, o=off: f(m) + o
    return model, dict(method="reference sample + offset", offset_ppm=off, n_common=int(sel.sum()))
