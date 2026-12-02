"""Робастная модель ошибки массы: LOWESS-тренд + периодика по 1/m.

Выделено из legacy calibration.calibration; новые стадии используют только эти функции.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def lowess(x: np.ndarray, y: np.ndarray, pts: np.ndarray, frac: float,
           w: Optional[np.ndarray] = None) -> np.ndarray:
    """Локально-линейная регрессия с трикуб-весами (доля frac ближайших точек)."""
    n = len(x)
    k = min(n, max(int(np.ceil(frac * n)), 15))
    w = np.ones(n) if w is None else w
    out = np.empty(len(pts))
    for g, p in enumerate(pts):
        d = np.abs(x - p)
        idx = np.argpartition(d, k - 1)[:k]
        h = d[idx].max() * 1.0001 + 1e-9
        ww = (1 - (d[idx] / h) ** 3) ** 3 * w[idx]
        sw = ww.sum()
        if sw <= 0:
            out[g] = np.median(y)
            continue
        xm, ym = np.sum(ww * x[idx]) / sw, np.sum(ww * y[idx]) / sw
        sxx = np.sum(ww * (x[idx] - xm) ** 2)
        b = np.sum(ww * (x[idx] - xm) * (y[idx] - ym)) / sxx if sxx > 0 else 0.0
        out[g] = ym + b * (p - xm)
    return out


def harmonics(m, period: float, H: int) -> np.ndarray:
    ph = 2 * np.pi / (period * np.asarray(m, float))
    return np.vstack([f(h * ph) for h in range(1, H + 1) for f in (np.cos, np.sin)]).T


def local_harmonic_coefs(x, r, w, period, H, knots, amp_frac=0.3):
    X = harmonics(x, period, H)
    n = len(x)
    k = min(n, max(int(np.ceil(amp_frac * n)), 30))
    out = np.zeros((len(knots), 2 * H))
    for g, p in enumerate(knots):
        d = np.abs(x - p)
        idx = np.argpartition(d, k - 1)[:k]
        h = d[idx].max() * 1.0001 + 1e-9
        ww = np.sqrt((1 - (d[idx] / h) ** 3) ** 3 * w[idx])[:, None]
        out[g], *_ = np.linalg.lstsq(X[idx] * ww, r[idx] * ww[:, 0], rcond=None)
    return out


class ErrorModel:
    """Ошибка (ppm, измерено − эталон) как функция m/z: тренд + периодика по 1/m."""

    def __init__(self, x, trend, period, coef, knots, H, taper):
        self.x, self.trend, self.period, self.coef = x, trend, period, coef
        self.knots, self.H, self.taper = knots, H, taper
        self.xmin, self.xmax = x.min(), x.max()

    def trend_at(self, m):
        return np.interp(m, self.x, self.trend)

    def periodic_at(self, m):
        m = np.asarray(m, float)
        if self.period is None:
            return np.zeros_like(m)
        C = np.vstack([np.interp(m, self.knots, self.coef[:, j])
                       for j in range(self.coef.shape[1])]).T
        p = np.sum(harmonics(m, self.period, self.H) * C, axis=1)
        out = np.maximum(self.xmin - m, 0) + np.maximum(m - self.xmax, 0)
        return p * np.exp(-(out / self.taper) ** 2)

    def __call__(self, m):
        return self.trend_at(m) + self.periodic_at(m)


def fit_error_model(x, y, frac, period, H, taper, iters=4):
    """Backfitting тренда и периодики, робастные (бисквадратные) веса."""
    o = np.argsort(x)
    x, y = x[o], y[o]
    knots = np.linspace(x.min(), x.max(), 40)
    w = np.ones(len(x))
    per = np.zeros(len(x))
    coef = None
    for _ in range(iters):
        tr = lowess(x, y - per, x, frac, w)
        if period is not None:
            coef = local_harmonic_coefs(x, y - tr, w, period, H, knots)
            C = np.vstack([np.interp(x, knots, coef[:, j])
                           for j in range(coef.shape[1])]).T
            per = np.sum(harmonics(x, period, H) * C, axis=1)
        r = y - tr - per
        s = 6 * np.median(np.abs(r)) + 1e-9
        w = np.clip(1 - (r / s) ** 2, 0, None) ** 2
    trend = lowess(x, y - per, x, frac, w)
    return ErrorModel(x, trend, period, coef, knots, H, taper), w


def find_period(x, r, period_range, n=6000):
    """Период синусоиды по 1/m, лучше всего описывающей остатки r: (период, R²)."""
    def r2_of(P):
        ph = 2 * np.pi / (P * x)
        X = np.vstack([np.cos(ph), np.sin(ph), np.ones_like(x)]).T
        b, *_ = np.linalg.lstsq(X, r, rcond=None)
        return 1 - np.sum((r - X @ b) ** 2) / np.sum((r - r.mean()) ** 2)
    Ps = np.geomspace(period_range[0], period_range[1], n)
    r2 = np.array([r2_of(P) for P in Ps])
    P0 = Ps[int(np.argmax(r2))]
    fine = np.linspace(P0 * 0.995, P0 * 1.005, 201)
    r2f = np.array([r2_of(P) for P in fine])
    return float(fine[int(np.argmax(r2f))]), float(r2f.max())


def cv_error_model(x, y, frac, period, H, taper, k=5):
    """Медиана |ошибки| на отложенных калибрантах (k-кратная перекрёстная проверка)."""
    fold = np.random.default_rng(0).integers(0, k, len(x))
    res = []
    for f in range(k):
        tr, te = fold != f, fold == f
        mod, _ = fit_error_model(x[tr], y[tr], frac, period, H, taper, iters=3)
        res.append(np.abs(y[te] - mod(x[te])))
    return float(np.median(np.concatenate(res)))
