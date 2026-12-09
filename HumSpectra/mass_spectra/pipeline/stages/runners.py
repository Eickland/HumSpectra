"""Реализации стадий classic_2026 поверх текущих функций (этап 1.5)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional, Type

import numpy as np
import pandas as pd

from ..assignment import adaptive_tolerance, assign_nearest, label_isotopes, mark_duplicates
from ..baseline import BaselineRunner
from ..chofit import ChofitRunner
from ..contaminants import esi_negative_contaminants, polyether_series
from ..convert import convert_to_mzml
from ..descriptors import formula_metrics
from ..library import cho_subset, formula_library
from ..noise import local_noise
from ..peak_calibration import calibrate_peaks, mass_accuracy
from ..peaks import looks_centroided, pick_peaks, read_profile
from ..peaks_wavelet import WaveletRunner
from ..tables import ensure_mass_intensity, read_peak_table
from ..contracts import FORMULAS_COLUMNS as FORMULA_COLUMNS
from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, Spectrum, StepResult
from ..core.registry import AlgorithmCard
from .calibrate_auto import AutoRunner
from .calibrate_composite import CompositeRunner
from .calibrate_mass_diff import MassDiffRunner
from .calibrate_reference import ReferenceOffsetRunner
from .catalog import CARDS
from .params import (
    AssignmentParams, BaselineParams, CalibrationParams, ChofitParams, CleanupParams,
    ConvertParams, DescriptorParams, IsotopeParams, LibraryParams, NoiseParams,
    NomCalibrationParams, NomspectraDescriptorParams, PeakTableParams, PeaksParams,
    ReadParams, TmdsAutoParams, TmdsParams, WaveletParams,
)
from ..tmds import enrich_by_tmds

FORMULA_COLUMNS = list(FORMULA_COLUMNS)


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


class PeakTableRunner:
    """[TABLE-IN] Таблица пиков CSV/TXT/TSV/XLSX/XLS → ``ctx.spectrum``/``ctx.peaks``.

    Заменяет ``convert → read → noise → peaks`` для уже извлечённых спектров.
    Шум для ``SN`` берётся из колонки ``noise``, затем из ``SN``, иначе —
    квантиль интенсивностей (``noise_quantile``, не ниже ``noise_floor``).
    """

    def run(self, ctx: SpectrumContext, params: PeakTableParams) -> StepResult:
        frame = read_peak_table(ctx.source, sep=params.sep, sheet=params.sheet,
                                engine=params.engine, auto_mapper=params.auto_mapper)
        frame = ensure_mass_intensity(frame, ctx.source)
        if params.mapper:
            frame = frame.rename(columns=params.mapper)
            frame = ensure_mass_intensity(frame, ctx.source)

        if params.intens_min is not None:
            frame = frame.loc[frame["intensity"] > params.intens_min]
        if params.intens_max is not None:
            frame = frame.loc[frame["intensity"] < params.intens_max]
        if params.mass_min is not None:
            frame = frame.loc[frame["mass"] > params.mass_min]
        if params.mass_max is not None:
            frame = frame.loc[frame["mass"] < params.mass_max]

        frame = frame[["mass", "intensity"]
                      + [c for c in ("noise", "SN") if c in frame.columns]].copy()
        frame["mass"] = pd.to_numeric(frame["mass"], errors="coerce")
        frame["intensity"] = pd.to_numeric(frame["intensity"], errors="coerce")
        frame = frame[np.isfinite(frame["mass"]) & np.isfinite(frame["intensity"])
                      & (frame["intensity"] >= 0)]
        frame = frame.sort_values("mass").reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"{ctx.source}: после фильтров не осталось пиков")

        mz = frame["mass"].to_numpy(float)
        intensity = frame["intensity"].to_numpy(float)
        noise = self._noise(frame, intensity, params)
        peaks = pd.DataFrame({"mz": mz, "intensity": intensity, "noise": noise,
                              "SN": intensity / noise, "apex": np.arange(len(mz))})

        ctx.peaks = peaks
        ctx.noise = noise
        ctx.spectrum = Spectrum(mz, intensity, {
            "source": str(ctx.source),
            "format": Path(ctx.source).suffix.lower(),
            "centroided": True,
        })
        ctx.meta["n_scans"] = 1
        return StepResult(output=peaks, metrics={
            "points": int(len(peaks)),
            "noise": float(np.median(noise)),
            "format": Path(ctx.source).suffix.lower(),
        })

    @staticmethod
    def _noise(frame: pd.DataFrame, intensity: np.ndarray, params: PeakTableParams) -> np.ndarray:
        floor = float(params.noise_floor)
        if params.use_columns and "noise" in frame.columns:
            noise = pd.to_numeric(frame["noise"], errors="coerce").to_numpy(float)
            noise = np.where(np.isfinite(noise), noise, floor)
        elif params.use_columns and "SN" in frame.columns:
            sn = pd.to_numeric(frame["SN"], errors="coerce").to_numpy(float)
            noise = np.where(np.isfinite(sn) & (sn > 0), intensity / np.where(sn > 0, sn, 1.0), floor)
        else:
            noise = np.full_like(intensity, float(np.quantile(intensity, params.noise_quantile)))
        return np.maximum(noise, floor)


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
        ctx.meta["sign"] = params.sign  # [NOM-EXT] режим ионизации для калибровки NOMspectra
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


class NomCalibrationRunner:
    """[NOM-EXT] Калибровка NOMspectra до ``assign``.

    Строит NOM ``ErrorTable`` (assign/MDM/etalon) по сырым пикам и переводит её
    в ``CalibrationModel``: ``mz_cal = mz/(1 + ppm·1e-6)``, где ppm — поправка
    NOM с обратным знаком. Дальше обычный ``assign`` работает по ``mz_cal``.
    """

    def run(self, ctx: SpectrumContext, params: NomCalibrationParams) -> StepResult:
        from ..nomspectra.bridge import error_table_to_model
        from ..nomspectra.recal import ErrorTable
        from ..nomspectra.spectrum import NomSpectrum

        peaks = ctx.require("peaks")
        used = peaks[peaks["SN"] >= params.calib_sn] if params.calib_sn > 0 else peaks
        if len(used) < params.min_points:
            raise ValueError(f"калибровка NOMspectra: {len(used)} пиков < min_points="
                             f"{params.min_points}; уменьшите calib_sn или min_points")

        mode = params.mode or ctx.meta.get("sign", "-")
        spec = NomSpectrum(table=pd.DataFrame({
            "mass": used["mz"].to_numpy(float),
            "intensity": used["intensity"].to_numpy(float)}))

        table = None
        note = ""
        try:
            if params.method == "assign":
                et = ErrorTable.assign_error(spec, ppm=params.ppm,
                                             brutto_dict=params.brutto_dict,
                                             mode=mode, show_map=False)
            elif params.method == "mdm":
                et = ErrorTable.massdiff_error(spec, show_map=False)
            else:
                etalon = NomSpectrum.read_table(str(params.etalon))
                et = ErrorTable.etalon_error(spec, etalon, quart=params.quart,
                                             ppm=params.ppm, show_map=False)
            table = et.table
            if table is None or len(table) < params.min_bins:
                raise ValueError(f"карта ошибок короче min_bins={params.min_bins}")
            ppm_values = pd.to_numeric(table["ppm"], errors="coerce").to_numpy(float)
            if not np.isfinite(ppm_values).all():
                raise ValueError("карта ошибок содержит NaN/inf")
            model = error_table_to_model(table, params.extrapolate)
        except Exception as exc:  # noqa: BLE001 — NOM KDE бывает вырожден
            note = f"{type(exc).__name__}: {exc}"
            if params.fallback == "error":
                raise
            if params.fallback == "median" and params.method == "assign":
                model = _constant_model(_median_nom_ppm(spec, params, mode))
            else:
                if params.fallback == "median":
                    note += " (median доступен только для method='assign'; поправка 0)"
                model = _constant_model(0.0)

        calib_ppm = np.asarray(model(peaks["mz"].to_numpy(float)), dtype=float)
        peaks["calib_ppm"] = calib_ppm
        peaks["mz_cal"] = peaks["mz"] / (1.0 + calib_ppm * 1e-6)

        report = self._report(params, mode, table, calib_ppm, len(used), note)
        cm = CalibrationModel(kind="nomspectra_error", params=params.model_dump(mode="json"),
                              predict=model, report=report)
        ctx.calibration = cm
        ctx.meta["sign"] = mode
        metrics = {"n": int(len(used)), "bins": int(report.get("bins") or 0),
                   "corr_median_ppm": float(np.median(calib_ppm)),
                   "fallback": int(bool(report.get("fallback")))}
        if report.get("rms") is not None:
            metrics["rms_ppm"] = float(report["rms"])
        return StepResult(output=cm, metrics=metrics)

    @staticmethod
    def _report(params: NomCalibrationParams, mode: str,
                table: Optional[pd.DataFrame], calib_ppm: np.ndarray,
                n_points: int, note: str) -> Dict[str, object]:
        report: Dict[str, object] = {
            "kind": "nomspectra_error", "method": params.method, "mode": mode,
            "source": "nomspectra.ErrorTable", "n": int(n_points), "period": None,
            "fallback": table is None, "note": note or None,
            "corr_median": float(np.median(calib_ppm)) if len(calib_ppm) else None,
        }
        if table is not None and len(table):
            ppm = pd.to_numeric(table["ppm"], errors="coerce").to_numpy(float)
            report.update({
                "bins": int(len(table)),
                "mz_min": float(np.nanmin(table["mass"])),
                "mz_max": float(np.nanmax(table["mass"])),
                "ppm_min": float(np.nanmin(ppm)),
                "ppm_max": float(np.nanmax(ppm)),
                "ppm_median": float(np.nanmedian(ppm)),
                "rms": float(np.sqrt(np.nanmean(ppm ** 2))),
                "mad": float(np.nanmedian(np.abs(ppm - np.nanmedian(ppm)))),
            })
        return report


def _constant_model(value: float):
    """Модель поправки: одна и та же ppm для всех масс."""
    def predict(mz):
        return np.full(np.asarray(mz, dtype=float).shape, float(value), dtype=float)
    return predict


def _median_nom_ppm(spec, params: NomCalibrationParams, mode: str) -> float:
    """Fallback: медиана ошибки приписывания NOMspectra (поправка, ppm)."""
    assigned = spec.assign(rel_error=params.ppm, brutto_dict=params.brutto_dict, sign=mode)
    assigned = assigned.calc_mass().calc_error()
    rel = pd.to_numeric(assigned.table["rel_error"], errors="coerce").dropna()
    if not len(rel):
        raise ValueError("калибровка NOMspectra: нет приписанных пиков для медианы")
    return float(-np.median(rel))


class AssignRunner:
    def run(self, ctx: SpectrumContext, params: AssignmentParams) -> StepResult:
        peaks = ctx.require("peaks")
        lib = ctx.require("library")
        cho = ctx.require("cho")
        # [STAGE-DEPS] calibrate можно пропустить: тогда работаем по сырым m/z
        mz_cal = (peaks["mz_cal"] if "mz_cal" in peaks.columns else peaks["mz"]).to_numpy()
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
        A = assign_nearest(mz_cal, lib, tol_vec, charge_max=params.charge_max)
        base = peaks.drop(columns=[c for c in ("charge",) if c in peaks.columns])
        table = pd.concat([base.reset_index(drop=True), A], axis=1)
        ctx.table = table
        ctx.meta.update(sigma_ppm=sigma, n_strong=n_sig, assign_tol_ppm=tol,
                        assign_tol_min=float(np.min(tol_vec)),
                        assign_tol_max=float(np.max(tol_vec)),
                        charge_max=int(params.charge_max))
        return StepResult(output=table, metrics={
            "sigma_ppm": None if not np.isfinite(sigma) else float(sigma),
            "n_strong": int(n_sig), "assign_tol_ppm": float(tol),
            "tol_min": float(np.min(tol_vec)), "tol_max": float(np.max(tol_vec))})


class TmdsRunner:
    """[NOM-EXT] Нативное TMDS-обогащение уже приписанной таблицы."""

    def run(self, ctx: SpectrumContext, params: TmdsParams) -> StepResult:
        table = ctx.require("table")
        charge_max = params.charge_max or ctx.meta.get("charge_max", 1)
        out, report = enrich_by_tmds(table, params, sign=ctx.meta.get("sign", "-"),
                                     charge_max=int(charge_max))
        report["fallback"] = report.get("status") != "ok"
        if report["fallback"] and params.fallback == "error":
            raise RuntimeError(f"TMDS: {report.get('status')}")
        ctx.table = out
        ctx.meta["tmds_report"] = report
        return StepResult(output=out, metrics={
            "anchors": int(report.get("anchors_used", report.get("anchors", 0))),
            "tmds": int(report.get("tmds", 0)),
            "added": int(report.get("added", 0)),
            "c13_filtered": int(report.get("c13_filtered", 0)),
            "fallback": int(bool(report["fallback"]))})


class TmdsAutoRunner:
    """[NOM-EXT] nearest + нативное TMDS в одной стадии assign."""

    def run(self, ctx: SpectrumContext, params: TmdsAutoParams) -> StepResult:
        AssignRunner().run(ctx, params.assign)
        table = ctx.require("table")
        charge_max = params.tmds.charge_max or params.assign.charge_max
        out, report = enrich_by_tmds(table, params.tmds,
                                     sign=ctx.meta.get("sign", "-"),
                                     charge_max=int(charge_max))
        report["fallback"] = report.get("status") != "ok"
        if report["fallback"] and params.tmds.fallback == "error":
            raise RuntimeError(f"TMDS: {report.get('status')}")
        ctx.table = out
        ctx.meta["tmds_report"] = report
        return StepResult(output=out, metrics={
            "anchors": int(report.get("anchors_used", report.get("anchors", 0))),
            "tmds": int(report.get("tmds", 0)),
            "added": int(report.get("added", 0)),
            "c13_filtered": int(report.get("c13_filtered", 0)),
            "fallback": int(bool(report["fallback"]))})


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
        for col in ("assigned", "duplicate_formula"):
            if col not in table.columns:  # [STAGE-DEPS] isotopes можно пропустить
                table[col] = False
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
        # [STAGE-DEPS] стадии-флаги (isotopes/contaminants/polyether/blank) могут быть пропущены
        for col, default in (("assigned", False), ("duplicate_formula", False),
                             ("contaminant", ""), ("polyether_series", False),
                             ("in_blank", False)):
            if col not in table.columns:
                table[col] = default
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


def _base_formulas(table: pd.DataFrame):
    """[STAGE-DEPS] Таблица пиков → формулы HumSpectra (без NOM-дескрипторов).

    Восстанавливает обязательные для контракта `formulas` колонки, если
    ``calibrate``/``cleanup``/``isotopes`` пропущены.
    """
    table = table.rename(columns={"mz": "mz_raw"})
    if "mz_cal" not in table.columns:
        table["mz_cal"] = table["mz_raw"]
    if "final" not in table.columns:
        mask = (table["assigned"] if "assigned" in table.columns
                else pd.Series(True, index=table.index))
        if "duplicate_formula" in table.columns:
            mask = mask & ~table["duplicate_formula"]
        table["final"] = mask.fillna(False).astype(bool)
    if "charge" not in table.columns:  # [CONTRACT-V2] калибровку/assign можно пропустить
        table["charge"] = 1
    F = formula_metrics(table[table["final"]].copy())
    F["rel_intensity"] = F["intensity"] / F["intensity"].sum() if len(F) else []
    if "S34_check" not in F.columns:  # [STAGE-DEPS] isotopes можно пропустить
        F["S34_check"] = ""
    return table, F[FORMULA_COLUMNS].reset_index(drop=True)


class DescriptorsRunner:
    def run(self, ctx: SpectrumContext, params: DescriptorParams) -> StepResult:
        table, F = _base_formulas(ctx.require("table"))
        ctx.table = table
        ctx.formulas = F
        return StepResult(output=F, metrics={"n_formulas": int(len(F))})


class NomspectraDescriptorsRunner:
    """[NOM-EXT] Единый набор дескрипторов NOMspectra поверх формул HumSpectra.

    Работает в общем (classic/table) конструкторе: если `ctx.formulas` ещё нет,
    сначала строит базовые формулы (``formula_metrics``), затем добавляет
    NOM-колонки ``AI_nom``, ``CRAM_nom``, ``DBE_AI``, ``CAI``, ``Ke``, ``KMD``,
    ``brutto``, ``class_nom``. Совпадающие по определению колонки (`DBE`,
    `DBE-O`, `DBE-OC`, `H/C`, `O/C`, `NOSC`) не дублируются.
    """

    def run(self, ctx: SpectrumContext, params: NomspectraDescriptorParams) -> StepResult:
        from ..nomspectra.bridge import nom_descriptors_from_formulas

        if ctx.formulas is None:
            table, F = _base_formulas(ctx.require("table"))
            ctx.table = table
            key = ["formula", "charge"] if "charge" in F.columns else ["formula"]
            F = F.drop_duplicates(key, keep="first").reset_index(drop=True)
        else:
            F = ctx.formulas.copy()

        extras = nom_descriptors_from_formulas(
            F, how=params.mol_class,
            add_ai=params.add_ai, add_cram=params.add_cram,
            add_kendrick=params.add_kendrick, add_class=params.add_class,
            add_brutto=params.add_brutto)
        for col in extras.columns:
            F[col] = extras[col].to_numpy()
        ctx.formulas = F.reset_index(drop=True)
        return StepResult(output=ctx.formulas, metrics={
            "n_formulas": int(len(F)), "n_nom_columns": int(len(extras.columns))})


RUNNERS: Dict[tuple, Type] = {
    ("convert", "msconvert_profile"): ConvertRunner,
    ("read", "mzml_profile"): ReadRunner,
    ("load", "peak_table"): PeakTableRunner,
    ("baseline", "lower_envelope"): BaselineRunner,
    ("baseline", "rolling"): BaselineRunner,
    ("baseline", "asls"): BaselineRunner,
    ("baseline", "snip"): BaselineRunner,
    ("baseline", "polyfit"): BaselineRunner,
    ("noise", "local_robust"): NoiseRunner,
    ("peaks", "local_max_parabola"): PeaksRunner,
    ("peaks", "wavelet"): WaveletRunner,
    ("calibrate", "hough_lowess"): CalibrateRunner,
    ("calibrate", "mass_diff"): MassDiffRunner,
    ("calibrate", "composite"): CompositeRunner,
    ("calibrate", "auto"): AutoRunner,
    ("calibrate", "reference_offset"): ReferenceOffsetRunner,
    ("calibrate", "nomspectra_error"): NomCalibrationRunner,
    ("library", "brutto_rules"): LibraryRunner,
    ("assign", "nearest"): AssignRunner,
    ("assign", "chofit"): ChofitRunner,
    ("assign", "tmds"): TmdsRunner,
    ("assign", "tmds_auto"): TmdsAutoRunner,
    ("isotopes", "delta_mass"): IsotopesRunner,
    ("cleanup", "contaminants"): ContaminantsRunner,
    ("cleanup", "polyether"): PolyetherRunner,
    ("cleanup", "blank"): BlankRunner,
    ("cleanup", "filters"): FiltersRunner,
    ("descriptors", "formula_metrics"): DescriptorsRunner,
    ("descriptors", "nomspectra_metrics"): NomspectraDescriptorsRunner,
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
