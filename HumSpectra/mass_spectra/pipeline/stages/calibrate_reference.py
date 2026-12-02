"""Reference-offset калибровка: сдвиг относительно эталонной пробы (этап 3)."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, StepResult
from ..library import nearest
from .params import ReferenceOffsetParams


def calibrate_reference_offset(peaks: pd.DataFrame, ref_mz: np.ndarray,
                               ref_model: Callable, p: ReferenceOffsetParams):
    """Найти постоянный сдвиг между сырыми массами пробы и эталона."""
    pm = peaks["mz"].to_numpy(float)
    ref = np.sort(np.asarray(ref_mz, float))
    _, err = nearest(ref, pm)
    near = np.abs(err) <= p.window_ppm
    n_common = int(near.sum())
    if n_common < p.min_common:
        model = lambda m, f=ref_model: f(m)
        report = {"kind": "reference_offset", "offset_ppm": 0.0, "n_common": n_common,
                  "fallback": True, "mode_ppm": None}
        return model, report

    bins = np.arange(-p.window_ppm, p.window_ppm + 0.01, p.bin_ppm)
    h, edges = np.histogram(err[near], bins=bins)
    k = int(np.argmax(np.convolve(h, [1, 1, 1], "same")))
    mode = float(edges[k] + p.bin_ppm / 2)
    sel = near & (np.abs(err - mode) < p.select_ppm)
    offset = float(np.median(err[sel])) if sel.sum() else mode
    model = lambda m, f=ref_model, o=offset: f(m) + o
    report = {"kind": "reference_offset", "offset_ppm": offset, "mode_ppm": mode,
              "n_common": int(sel.sum()), "fallback": False}
    return model, report


class ReferenceOffsetRunner:
    def run(self, ctx: SpectrumContext, params: ReferenceOffsetParams) -> StepResult:
        peaks = ctx.require("peaks")
        ref_mz = ctx.meta.get("reference_mz")
        ref_model = ctx.meta.get("reference_model")
        if ref_mz is None or ref_model is None:
            raise ValueError("reference_mz/reference_model are required for reference_offset")
        model, report = calibrate_reference_offset(peaks, ref_mz, ref_model, params)
        cm = CalibrationModel(kind="reference_offset",
                              params={"algorithm": "reference_offset",
                                      **params.model_dump(mode="json"),
                                      "offset_ppm": report["offset_ppm"],
                                      "n_common": report["n_common"]},
                              predict=model, report=report)
        ctx.calibration = cm
        peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
        peaks["mz_cal"] = peaks["mz"] / (1.0 + peaks["calib_ppm"] * 1e-6)
        return StepResult(output=cm, metrics={
            "offset_ppm": report["offset_ppm"], "n_common": report["n_common"],
            "fallback": report["fallback"]})
