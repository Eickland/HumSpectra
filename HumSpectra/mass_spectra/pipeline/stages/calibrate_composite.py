"""Композитная калибровка: load-поправка + Hough/LOWESS + sigma(m) (этап 2.2)."""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, StepResult
from ..library import nearest
from ..peak_calibration import calibrate_peaks, mass_accuracy
from .params import CompositeParams


def load_ppm(ctx: SpectrumContext, p: CompositeParams) -> float:
    if p.load_ppm is not None:
        return float(p.load_ppm)
    tic = ctx.meta.get("tic_per_scan")
    if tic and p.load_b:
        return float(p.load_a + p.load_b * np.log10(float(tic) / p.load_ref))
    return float(p.load_a)


def _sigma_curve(peaks: pd.DataFrame, mz_cal: np.ndarray, cho: pd.DataFrame,
                 bins: int) -> Tuple[Optional[Callable], list]:
    sn = peaks["SN"].to_numpy(float)
    sel = sn >= 10
    if sel.sum() < 30:
        return None, []
    _, err = nearest(cho["mz"].to_numpy(float), mz_cal[sel])
    m = mz_cal[sel]
    edges = np.quantile(m, np.linspace(0.0, 1.0, bins + 1))
    centers, sigmas = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (m >= lo) & (m <= hi)
        if s.sum() < 20:
            continue
        e = err[s]
        centers.append(float(np.median(m[s])))
        sigmas.append(float(max(1.4826 * np.median(np.abs(e - np.median(e))), 0.01)))
    if len(centers) < 2:
        return None, []
    centers_a, sig_a = np.array(centers), np.array(sigmas)
    curve = lambda x, c=centers_a, s=sig_a: np.interp(np.asarray(x, float), c, s,
                                                      left=s[0], right=s[-1])
    return curve, [[float(c), float(s)] for c, s in zip(centers, sigmas)]


def calibrate_composite(peaks: pd.DataFrame, cho: pd.DataFrame, p: CompositeParams,
                        tic_per_scan: Optional[float] = None,
                        load_model: Optional[dict] = None):
    if load_model and tic_per_scan:
        load = load_model["a"] + load_model["b"] * np.log10(
            float(tic_per_scan) / float(load_model["ref"]))
        load_source = "model"
    elif p.load_ppm is not None:
        load = p.load_ppm
        load_source = "param"
    else:
        load = p.load_a + (p.load_b * np.log10(tic_per_scan / p.load_ref)
                           if (tic_per_scan and p.load_b) else 0.0)
        load_source = "param"
    load = float(load)

    pk = peaks.copy()
    pk["mz"] = peaks["mz"].to_numpy(float) / (1.0 + load * 1e-6)
    model_h, report_h = calibrate_peaks(
        pk, cho, calib_sn=p.hough.calib_sn, n_strong=p.hough.n_strong,
        max_shift_ppm=p.hough.max_shift_ppm,
        max_slope=p.hough.max_slope_ppm_per_100da, periodic=p.hough.periodic,
        period_range=p.hough.period_range, tolerances=p.hough.tolerances,
        min_calibrants=p.hough.min_calibrants)
    report_h = report_h or {}
    if model_h is None:
        model_h = lambda m: np.zeros_like(np.asarray(m, float))

    def total(m):
        m = np.asarray(m, float)
        return load + np.asarray(model_h(m / (1.0 + load * 1e-6)), float)

    mz_cal = peaks["mz"].to_numpy(float) / (1.0 + total(peaks["mz"].to_numpy(float)) * 1e-6)
    sigma_curve, sigma_bins = (_sigma_curve(peaks, mz_cal, cho, p.sigma_bins)
                               if p.use_sigma_curve else (None, []))
    report = {"kind": "composite", "load_ppm": load, "load_source": load_source,
              "hough": report_h, "sigma_bins": sigma_bins,
              "n": report_h.get("n"), "rms": report_h.get("rms")}
    params = {"algorithm": "composite", "load_ppm": load,
              "hough": p.hough.model_dump(mode="json"),
              "sigma_bins": p.sigma_bins, "use_sigma_curve": p.use_sigma_curve}
    model = CalibrationModel(kind="composite", params=params, predict=total,
                             report=report)
    return model, sigma_curve, report


class CompositeRunner:
    def run(self, ctx: SpectrumContext, params: CompositeParams) -> StepResult:
        peaks = ctx.require("peaks")
        cho = ctx.require("cho")
        model, sigma_curve, report = calibrate_composite(
            peaks, cho, params, tic_per_scan=ctx.meta.get("tic_per_scan"),
            load_model=ctx.meta.get("load_model"))
        ctx.calibration = model
        if sigma_curve is not None:
            ctx.meta["sigma_curve"] = sigma_curve
        peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
        peaks["mz_cal"] = peaks["mz"] / (1.0 + peaks["calib_ppm"] * 1e-6)
        return StepResult(output=model, metrics={
            "load_ppm": report["load_ppm"], "n": report.get("n"),
            "rms": report.get("rms"), "sigma_bins": len(report["sigma_bins"])})
