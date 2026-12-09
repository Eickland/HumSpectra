"""Базовая линия профиля: нижний конверт или asymmetric least squares."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .core.context import SpectrumContext
from .core.data import Spectrum, StepResult
from .stages.params import (
    ALSBaselineParams, BaselineParams, PolyfitParams, RollingBaselineParams, SNIPParams,
)


def estimate_baseline(mz: np.ndarray, intensity: np.ndarray,
                      p) -> np.ndarray:
    mz = np.asarray(mz, float)
    I = np.asarray(intensity, float)
    if isinstance(p, SNIPParams):
        return _snip(I, p.iterations, p.decreasing, p.log_transform)
    if isinstance(p, PolyfitParams):
        return _polyfit(mz, I, p.window_da, p.order, p.quantile)
    method = getattr(p, "method", None)
    if method is None:
        method = "asls" if isinstance(p, ALSBaselineParams) else "rolling"
    if method == "asls":
        return _asls(I, p.lam, p.p, p.iterations)
    return _rolling_lower(mz, I, p.window_da, p.quantile)


def _rolling_lower(mz: np.ndarray, I: np.ndarray, window_da: float,
                   quantile: float) -> np.ndarray:
    if len(mz) == 0:
        return np.zeros(0)
    lo, hi = float(mz[0]), float(mz[-1])
    edges = np.arange(lo, hi + window_da, window_da)
    if len(edges) < 2:
        return np.full_like(I, np.quantile(I, quantile))
    centers, values = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (mz >= a) & (mz < b)
        if sel.any():
            centers.append((a + b) / 2)
            values.append(float(np.quantile(I[sel], quantile)))
    if not centers:
        return np.full_like(I, np.quantile(I, quantile))
    return np.interp(mz, centers, values, left=values[0], right=values[-1])


def _asls(y: np.ndarray, lam: float, p: float, iterations: int) -> np.ndarray:
    n = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(n, n - 2))
    w = np.ones(n)
    z = y.copy()
    for _ in range(iterations):
        W = sparse.spdiags(w, 0, n, n)
        z = spsolve(W + lam * (D @ D.T), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def _snip(y: np.ndarray, iterations: int, decreasing: bool,
          log_transform: bool) -> np.ndarray:
    v = np.asarray(y, float).copy()
    if log_transform:
        v = np.log(np.log(np.sqrt(np.clip(v, 0, None) + 1.0) + 1.0) + 1.0)
    windows = range(iterations, 0, -1) if decreasing else range(1, iterations + 1)
    for p in windows:
        if 2 * p >= len(v):
            continue
        v[p:-p] = np.minimum(v[p:-p], 0.5 * (v[:-2 * p] + v[2 * p:]))
    if log_transform:
        v = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0
    return np.clip(v, 0.0, None)


def _polyfit(mz: np.ndarray, I: np.ndarray, window_da: float, order: int,
             quantile: float) -> np.ndarray:
    lo, hi = float(mz[0]), float(mz[-1])
    edges = np.arange(lo, hi + window_da, window_da)
    if len(edges) < max(order + 2, 3):
        return np.full_like(I, float(np.quantile(I, quantile)))
    centers, values = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (mz >= a) & (mz < b)
        if sel.any():
            centers.append((a + b) / 2.0)
            values.append(float(np.quantile(I[sel], quantile)))
    if len(centers) <= order:
        return np.full_like(I, float(np.quantile(I, quantile)))
    coef = np.polyfit(np.asarray(centers), np.asarray(values), order)
    return np.clip(np.polyval(coef, mz), 0.0, None)


class BaselineRunner:
    def run(self, ctx: SpectrumContext, params) -> StepResult:
        spec = ctx.require("spectrum")
        base = estimate_baseline(spec.mz, spec.intensity, params)
        corrected = np.clip(spec.intensity - base, 0.0, None)
        method = getattr(params, "method", None)
        if method is None:
            if isinstance(params, SNIPParams):
                method = "snip"
            elif isinstance(params, PolyfitParams):
                method = "polyfit"
            else:
                method = "asls" if isinstance(params, ALSBaselineParams) else "rolling"
        new = Spectrum(spec.mz, corrected, {**spec.meta, "baseline_method": method})
        ctx.spectrum = new
        ctx.meta["baseline"] = base
        ctx.meta["baseline_median"] = float(np.median(base))
        return StepResult(output=new, metrics={
            "baseline_median": float(np.median(base)),
            "removed_fraction": float(base.sum() / max(spec.intensity.sum(), 1e-12)),
        })
