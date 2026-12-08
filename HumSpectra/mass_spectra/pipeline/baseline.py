"""Базовая линия профиля: нижний конверт или asymmetric least squares."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .core.context import SpectrumContext
from .core.data import Spectrum, StepResult
from .stages.params import BaselineParams


def estimate_baseline(mz: np.ndarray, intensity: np.ndarray,
                      p: BaselineParams) -> np.ndarray:
    mz = np.asarray(mz, float)
    I = np.asarray(intensity, float)
    if p.method == "asls":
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


class BaselineRunner:
    def run(self, ctx: SpectrumContext, params: BaselineParams) -> StepResult:
        spec = ctx.require("spectrum")
        base = estimate_baseline(spec.mz, spec.intensity, params)
        corrected = np.clip(spec.intensity - base, 0.0, None)
        new = Spectrum(spec.mz, corrected, {**spec.meta, "baseline_method": params.method})
        ctx.spectrum = new
        ctx.meta["baseline"] = base
        ctx.meta["baseline_median"] = float(np.median(base))
        return StepResult(output=new, metrics={
            "baseline_median": float(np.median(base)),
            "removed_fraction": float(base.sum() / max(spec.intensity.sum(), 1e-12)),
        })
