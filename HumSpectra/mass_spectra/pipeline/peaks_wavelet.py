"""Пик-пикинг по вейвлет-преобразованию профиля (Ricker CWT)."""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .core.context import SpectrumContext
from .core.data import StepResult
from .stages.params import WaveletParams


def _ricker(n: int, width: float) -> np.ndarray:
    """Ricker (mexican hat) без scipy.signal.ricker."""
    n = max(5, int(n) | 1)
    t = np.arange(n, dtype=float) - (n - 1) / 2.0
    a = t / max(float(width), 1e-6)
    k = (1.0 - a * a) * np.exp(-0.5 * a * a)
    s = np.abs(k).sum()
    return k / s if s > 0 else k


def _cwt(I: np.ndarray, scales) -> np.ndarray:
    rows = []
    for w in scales:
        k = _ricker(int(6 * w), float(w))
        rows.append(np.convolve(I, k, mode="same"))
    return np.vstack(rows)


def _centroid(mz: np.ndarray, I: np.ndarray, k: int) -> tuple:
    """Параболический центроид по трём точкам (log, если возможно)."""
    if k <= 0 or k >= len(mz) - 1:
        return float(mz[k]), float(I[k])
    y0, y1, y2 = I[k - 1], I[k], I[k + 1]
    pos = y0 > 0 and y2 > 0
    if pos:
        l0, l1, l2 = np.log([y0, y1, y2])
        den = l0 - 2 * l1 + l2
        if den < 0:
            d = 0.5 * (l0 - l2) / den
            d = float(np.clip(d, -0.5, 0.5))
            return float(mz[k] + d * (mz[k + 1] - mz[k - 1]) / 2), float(np.exp(l1 - 0.25 * (l0 - l2) * d))
    den = y0 - 2 * y1 + y2
    if den < 0:
        d = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        return float(mz[k] + d * (mz[k + 1] - mz[k - 1]) / 2), float(y1)
    return float(mz[k]), float(y1)


def pick_peaks_wavelet(mz: np.ndarray, intensity: np.ndarray, noise: np.ndarray,
                       p: WaveletParams) -> pd.DataFrame:
    mz = np.asarray(mz, float)
    I = np.asarray(intensity, float)
    noise = np.asarray(noise, float)
    if len(I) < 5:
        return pd.DataFrame(columns=["mz", "intensity", "noise", "SN", "apex"])
    scales = np.arange(1, p.max_scale + 1)
    coef = _cwt(I, scales)
    cand: List[int] = []
    for row in np.atleast_2d(coef):
        idx, _ = find_peaks(np.abs(row), height=p.sn * noise, distance=p.merge_points)
        cand.extend(int(i) for i in idx if 0 < i < len(I) - 1)
    if not cand:
        return pd.DataFrame(columns=["mz", "intensity", "noise", "SN", "apex"])
    cand = sorted(set(cand))
    groups, current = [], [cand[0]]
    for k in cand[1:]:
        if k - current[-1] <= p.merge_points:
            current.append(k)
        else:
            groups.append(current)
            current = [k]
    groups.append(current)
    apex = [max(g, key=lambda k: I[k]) for g in groups]
    apex = [k for k in apex if I[k] >= p.sn * noise[k]]
    rows = []
    for k in apex:
        m, val = _centroid(mz, I, k)
        rows.append({"mz": m, "intensity": val, "noise": float(noise[k]),
                     "SN": float(val / noise[k]) if noise[k] > 0 else np.nan, "apex": int(k)})
    return pd.DataFrame(rows).sort_values("mz").reset_index(drop=True)


class WaveletRunner:
    def run(self, ctx: SpectrumContext, params: WaveletParams) -> StepResult:
        spec = ctx.require("spectrum")
        noise = ctx.require("noise")
        peaks = pick_peaks_wavelet(spec.mz, spec.intensity, noise, params)
        ctx.peaks = peaks
        return StepResult(output=peaks, metrics={
            "n_peaks": int(len(peaks)),
            "max_scale": int(params.max_scale),
            "method": "wavelet_ricker",
        })
