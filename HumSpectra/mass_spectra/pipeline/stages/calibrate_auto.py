"""Явная цепочка калибровки: composite -> mass_diff -> none (этап 2.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, StepResult
from .calibrate_composite import calibrate_composite
from .calibrate_mass_diff import calibrate_mass_diff
from .params import AutoParams


def _zero():
    return lambda m: np.zeros_like(np.asarray(m, float))


def calibrate_auto(peaks: pd.DataFrame, cho: pd.DataFrame, p: AutoParams,
                   tic_per_scan=None, load_model=None):
    model_c, curve, rep_c = calibrate_composite(peaks, cho, p.composite,
                                                tic_per_scan=tic_per_scan,
                                                load_model=load_model)
    n_cho = rep_c.get("n") or 0
    if n_cho >= p.cho_min:
        report = {"kind": "auto", "selected": "composite", "fallback_from": None,
                  "composite": rep_c, "mass_diff": None}
        cm = CalibrationModel(kind="auto",
                              params={"algorithm": "auto", "selected": "composite",
                                      "composite": model_c.params},
                              predict=model_c.predict, report=report)
        return cm, curve, report

    model_m, rep_m = calibrate_mass_diff(peaks, p.mass_diff)
    if not rep_m.get("fallback"):
        report = {"kind": "auto", "selected": "mass_diff", "fallback_from": "composite",
                  "composite": rep_c, "mass_diff": rep_m}
        cm = CalibrationModel(kind="mass_diff",
                              params={"algorithm": "mass_diff",
                                      "a": rep_m["a"], "b": rep_m["b"]},
                              predict=model_m, report=report)
        return cm, None, report

    report = {"kind": "auto", "selected": "none", "fallback_from": "mass_diff",
              "composite": rep_c, "mass_diff": rep_m,
              "reason": "too few CHO calibrants and no mass-difference pairs"}
    return CalibrationModel(kind="auto", params={"algorithm": "auto", "selected": "none"},
                            predict=_zero(), report=report), None, report


class AutoRunner:
    def run(self, ctx: SpectrumContext, params: AutoParams) -> StepResult:
        peaks = ctx.require("peaks")
        cho = ctx.require("cho")
        model, curve, report = calibrate_auto(peaks, cho, params,
                                              tic_per_scan=ctx.meta.get("tic_per_scan"),
                                              load_model=ctx.meta.get("load_model"))
        if report["selected"] == "none":
            model = CalibrationModel(kind="auto", params={"algorithm": "auto",
                                                          "selected": "none"},
                                     predict=_zero(), report=report)
        ctx.calibration = model
        if curve is not None:
            ctx.meta["sigma_curve"] = curve
        ctx.meta["calibration_choice"] = report["selected"]
        ctx.meta["calibration_fallback_from"] = report["fallback_from"]
        peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
        peaks["mz_cal"] = peaks["mz"] / (1.0 + peaks["calib_ppm"] * 1e-6)
        return StepResult(output=model, metrics={
            "selected": report["selected"], "fallback_from": report["fallback_from"],
            "n_cho": (report.get("composite") or {}).get("n"),
            "mass_diff_fallback": (report.get("mass_diff") or {}).get("fallback")})
