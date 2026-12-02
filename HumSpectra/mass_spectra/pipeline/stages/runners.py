"""Реализации стадий classic_2026 поверх текущих функций (этап 1.5)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, Type

import numpy as np
import pandas as pd

from ..assignment import adaptive_tolerance, assign_nearest, label_isotopes, mark_duplicates
from ..contaminants import esi_negative_contaminants, polyether_series
from ..convert import convert_to_mzml
from ..descriptors import formula_metrics
from ..library import cho_subset, formula_library
from ..noise import local_noise
from ..peak_calibration import calibrate_peaks, mass_accuracy
from ..peaks import looks_centroided, pick_peaks, read_profile
from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, Spectrum, StepResult
from ..core.registry import AlgorithmCard
from .calibrate_auto import AutoRunner
from .calibrate_composite import CompositeRunner
from .calibrate_mass_diff import MassDiffRunner
from .calibrate_reference import ReferenceOffsetRunner
from .catalog import CARDS
from .params import (
    AssignmentParams, CalibrationParams, CleanupParams, ConvertParams, DescriptorParams,
    IsotopeParams, LibraryParams, NoiseParams, PeaksParams, ReadParams,
)

FORMULA_COLUMNS = [
    "formula", "C", "H", "O", "N", "S", "theo_mz", "mz_cal", "err_ppm", "n_candidates",
    "intensity", "rel_intensity", "SN", "S34_check", "elemental_class", "H/C", "O/C",
    "DBE", "DBE-O", "DBE-OC", "AI", "AI_mod", "NOSC", "CRAM", "class_laszakovits", "square",
]


class ConvertRunner:
    def run(self, ctx: SpectrumContext, params: ConvertParams) -> StepResult:
        src = Path(ctx.source)
        if src.suffix.lower() == ".mzml":
            out = src
        else:
            out_dir = Path(ctx.meta.get("mzml_dir", src.parent / "mzml"))
            out = convert_to_mzml(src, out_dir, exe=params.exe, overwrite=params.overwrite,
                                  timeout=params.timeout_s, ms_levels=params.ms_levels,
                                  extra_filters=params.extra_filters)
        ctx.meta["mzml"] = str(out)
        return StepResult(output=Path(out), metrics={"path": str(out)})


class ReadRunner:
    def run(self, ctx: SpectrumContext, params: ReadParams) -> StepResult:
        path = ctx.meta.get("mzml", ctx.source)
        mz, I, n_scans = read_profile(path, ms_level=params.ms_level,
                                      use_pyopenms=params.use_pyopenms)
        if looks_centroided(mz):
            raise ValueError(f"{path}: центроидный спектр — нужен профильный mzML")
        spec = Spectrum(mz, I, {"source": str(path), "n_scans": int(n_scans)})
        ctx.spectrum = spec
        ctx.meta["n_scans"] = int(n_scans)
        return StepResult(output=spec, metrics={"points": len(mz), "scans": int(n_scans)})


class NoiseRunner:
    def run(self, ctx: SpectrumContext, params: NoiseParams) -> StepResult:
        spec = ctx.require("spectrum")
        noise, centers, values = local_noise(spec.mz, spec.intensity, params.window,
                                             params.min_points)
        ctx.noise = noise
        ctx.meta["noise_centers"] = centers
        ctx.meta["noise_values"] = values
        return StepResult(output=noise, metrics={
            "noise_min": float(np.min(values)), "noise_max": float(np.max(values)),
            "noise_ratio": float(np.max(values) / np.min(values)) if len(values) else None})


class PeaksRunner:
    def run(self, ctx: SpectrumContext, params: PeaksParams) -> StepResult:
        spec = ctx.require("spectrum")
        peaks = pick_peaks(spec.mz, spec.intensity, ctx.noise, sn=params.sn)
        ctx.peaks = peaks
        return StepResult(output=peaks, metrics={"n_peaks": int(len(peaks))})


class LibraryRunner:
    def run(self, ctx: SpectrumContext, params: LibraryParams) -> StepResult:
        lib = formula_library(params.elements, params.sign)
        ctx.library = lib
        ctx.cho = cho_subset(lib)
        return StepResult(output=lib, metrics={"n_library": int(len(lib)),
                                               "n_cho": int(len(ctx.cho))})


class CalibrateRunner:
    def run(self, ctx: SpectrumContext, params: CalibrationParams) -> StepResult:
        peaks = ctx.require("peaks")
        cho = ctx.require("cho")
        model, report = calibrate_peaks(
            peaks, cho, calib_sn=params.calib_sn, n_strong=params.n_strong,
            max_shift_ppm=params.max_shift_ppm,
            max_slope=params.max_slope_ppm_per_100da, periodic=params.periodic,
            period_range=params.period_range, tolerances=params.tolerances,
            min_calibrants=params.min_calibrants)
        report = report or {}
        cm = CalibrationModel(kind="hough_lowess", params=params.model_dump(mode="json"),
                              predict=model, report=report)
        ctx.calibration = cm
        peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
        peaks["mz_cal"] = peaks["mz"] / (1.0 + peaks["calib_ppm"] * 1e-6)
        metrics = {k: report.get(k) for k in ("n", "rms", "mad", "period") if k in report}
        return StepResult(output=cm, metrics=metrics)


class AssignRunner:
    def run(self, ctx: SpectrumContext, params: AssignmentParams) -> StepResult:
        peaks = ctx.require("peaks")
        lib = ctx.require("library")
        cho = ctx.require("cho")
        mz_cal = peaks["mz_cal"].to_numpy()
        sigma, n_sig = mass_accuracy(peaks, mz_cal, cho)
        curve = ctx.meta.get("sigma_curve")
        if params.tol_ppm is not None:
            tol = float(params.tol_ppm)
            tol_vec = tol
        elif curve is not None:
            tol_vec = np.clip(params.sigma_k * curve(mz_cal), params.tol_min, params.tol_max)
            tol = float(np.median(tol_vec))
        else:
            tol = adaptive_tolerance(sigma, params.sigma_k, params.tol_min, params.tol_max)
            tol_vec = tol
        A = assign_nearest(mz_cal, lib, tol_vec)
        table = pd.concat([peaks.reset_index(drop=True), A], axis=1)
        ctx.table = table
        ctx.meta.update(sigma_ppm=sigma, n_strong=n_sig, assign_tol_ppm=tol,
                        assign_tol_min=float(np.min(tol_vec)),
                        assign_tol_max=float(np.max(tol_vec)))
        return StepResult(output=table, metrics={
            "sigma_ppm": None if not np.isfinite(sigma) else float(sigma),
            "n_strong": int(n_sig), "assign_tol_ppm": float(tol),
            "tol_min": float(np.min(tol_vec)), "tol_max": float(np.max(tol_vec))})


class IsotopesRunner:
    def run(self, ctx: SpectrumContext, params: IsotopeParams) -> StepResult:
        table = ctx.require("table")
        table = label_isotopes(table, ppm=params.ppm, ratio_range=(params.ratio_min, params.ratio_max),
                               visible_sn=params.visible_sn)
        table["duplicate_formula"] = mark_duplicates(table)
        ctx.table = table
        return StepResult(output=table, metrics={
            "iso13C": int((table["isotope"] == "13C").sum()),
            "iso34S": int((table["isotope"] == "34S").sum()),
            "duplicate": int(table["duplicate_formula"].sum())})


class ContaminantsRunner:
    def run(self, ctx: SpectrumContext, params: CleanupParams) -> StepResult:
        table = ctx.require("table")
        if params.remove_contaminants:
            cont = esi_negative_contaminants(params.fatty_acids)
            table["contaminant"] = table["formula"].map(cont).fillna("")
        else:
            table["contaminant"] = ""
        ctx.table = table
        return StepResult(output=table, metrics={
            "removed_list": int((table["contaminant"] != "").sum())})


class PolyetherRunner:
    def run(self, ctx: SpectrumContext, params: CleanupParams) -> StepResult:
        table = ctx.require("table")
        table["polyether_series"] = False
        pool = table[table["assigned"] & ~table["duplicate_formula"]]
        if params.remove_polyether and len(pool):
            table.loc[pool.index, "polyether_series"] = polyether_series(pool)
        ctx.table = table
        return StepResult(output=table, metrics={
            "removed_polyether": int(table["polyether_series"].sum())})


class BlankRunner:
    def run(self, ctx: SpectrumContext, params: CleanupParams) -> StepResult:
        table = ctx.require("table")
        if params.remove_blank and ctx.blank_formulas is not None:
            table["in_blank"] = table["formula"].isin(ctx.blank_formulas)
        else:
            table["in_blank"] = False
        ctx.table = table
        return StepResult(output=table, metrics={"removed_blank": int(table["in_blank"].sum())})


class FiltersRunner:
    def run(self, ctx: SpectrumContext, params: CleanupParams) -> StepResult:
        table = ctx.require("table")
        C = table["C"].replace(0, np.nan)
        hc, oc = table["H"] / C, table["O"] / C
        table["passes_filters"] = (
            table["assigned"] & (hc >= params.hc_range[0]) & (hc <= params.hc_range[1])
            & (oc < params.oc_max) & (table["O"] >= params.o_min)).fillna(False).astype(bool)
        table["final"] = (table["passes_filters"] & ~table["duplicate_formula"]
                          & (table["contaminant"] == "") & ~table["polyether_series"]
                          & ~table["in_blank"])
        ctx.table = table
        return StepResult(output=table, metrics={
            "passes_filters": int(table["passes_filters"].sum()),
            "final": int(table["final"].sum())})


class DescriptorsRunner:
    def run(self, ctx: SpectrumContext, params: DescriptorParams) -> StepResult:
        table = ctx.require("table").rename(columns={"mz": "mz_raw"})
        ctx.table = table
        F = formula_metrics(table[table["final"]].copy())
        F["rel_intensity"] = F["intensity"] / F["intensity"].sum() if len(F) else []
        F = F[FORMULA_COLUMNS].reset_index(drop=True)
        ctx.formulas = F
        return StepResult(output=F, metrics={"n_formulas": int(len(F))})


RUNNERS: Dict[tuple, Type] = {
    ("convert", "msconvert_profile"): ConvertRunner,
    ("read", "mzml_profile"): ReadRunner,
    ("noise", "local_robust"): NoiseRunner,
    ("peaks", "local_max_parabola"): PeaksRunner,
    ("calibrate", "hough_lowess"): CalibrateRunner,
    ("calibrate", "mass_diff"): MassDiffRunner,
    ("calibrate", "composite"): CompositeRunner,
    ("calibrate", "auto"): AutoRunner,
    ("calibrate", "reference_offset"): ReferenceOffsetRunner,
    ("library", "brutto_rules"): LibraryRunner,
    ("assign", "nearest"): AssignRunner,
    ("isotopes", "delta_mass"): IsotopesRunner,
    ("cleanup", "contaminants"): ContaminantsRunner,
    ("cleanup", "polyether"): PolyetherRunner,
    ("cleanup", "blank"): BlankRunner,
    ("cleanup", "filters"): FiltersRunner,
    ("descriptors", "formula_metrics"): DescriptorsRunner,
}


def runner_cards() -> tuple:
    return tuple(replace(card, runner=RUNNERS[(card.stage, card.id)])
                 if (card.stage, card.id) in RUNNERS else card for card in CARDS)


def load_runners(registry) -> int:
    """Заменить metadata-карточки на карточки с runner."""
    n = 0
    for card in runner_cards():
        registry.remove(card.key)
        registry.add(card)
        n += 1
    return n
