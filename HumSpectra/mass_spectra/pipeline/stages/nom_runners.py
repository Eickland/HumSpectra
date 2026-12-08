"""Runners стадий NOMspectra (HumSpectra).

[NOM-PORT] Каждый runner — тонкая обёртка над функциями
``HumSpectra.mass_spectra.pipeline.nomspectra``; в докстринге указан маркер
``[NOM-SRC: ...]`` исходного метода NOMspectra. Состояние одного спектра
живёт в ``ctx.nom`` (``NomSpectrum``), сопутствующие таблицы — в ``ctx.meta``.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, Type

import numpy as np
import pandas as pd

from ..core.context import SpectrumContext
from ..core.data import Artifact, StepResult
from ..core.hashing import hash_file
from ..nomspectra import draw as nom_draw
from ..nomspectra.diff import Tmds, assign_by_tmds
from ..nomspectra.recal import ErrorTable, recallibrate
from ..nomspectra.spectrum import NomSpectrum
from .nom_catalog import NOM_CARDS
from .nom_params import (
    NomAssignByTmdsParams, NomAssignParams, NomBasicParams, NomCalcErrorParams,
    NomC13Params, NomDbeVsOParams, NomDensityParams, NomDescriptorsParams,
    NomExportParams, NomLoadParams, NomMetricsParams, NomMolClassParams,
    NomNoiseFilterParams, NomNormalizeParams, NomPlotParams, NomRecalParams,
    NomSetOpParams, NomSimilarityParams, NomSquaresParams, NomTmdsAssignParams,
    NomTmdsBruttoParams, NomTmdsCalcParams,
)


# --------------------------------------------------------------------- helpers

def _nom(ctx: SpectrumContext) -> NomSpectrum:
    spec = getattr(ctx, "nom", None)
    if spec is None:
        raise RuntimeError("context.nom is not set; run load/nom_table first")
    return spec


def _tmds(ctx: SpectrumContext) -> Tmds:
    tmds = ctx.meta.get("nom_tmds")
    if tmds is None:
        raise RuntimeError("context.meta['nom_tmds'] is not set; run tmds/nom_tmds_calc first")
    return tmds


def _finite(d: Dict[str, object]) -> Dict[str, float]:
    """Только конечные числа — metrics уходят в JSON провенанса без NaN."""
    out: Dict[str, float] = {}
    for k, v in d.items():
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out[str(k)] = x
    return out


def _assigned(spec: NomSpectrum) -> int:
    t = spec.table
    return int(t["assign"].sum()) if "assign" in t else 0


def _error_table(ctx: SpectrumContext, params: NomRecalParams) -> ErrorTable:
    spec = _nom(ctx)
    if params.method == "assign":
        return ErrorTable.assign_error(spec, ppm=params.ppm, brutto_dict=params.brutto_dict,
                                       mode=params.mode, show_map=False)
    if params.method == "mdm":
        return ErrorTable.massdiff_error(spec, show_map=False)
    if not params.etalon:
        raise ValueError("etalon path is required for method='etalon'")
    etalon = NomSpectrum.read_csv(params.etalon)
    return ErrorTable.etalon_error(spec, etalon, quart=params.quart, ppm=params.ppm, show_map=False)


# ----------------------------------------------------------------------- стадии

class NomLoadRunner:
    """[NOM-SRC: spectrum.py:63-166 Spectrum.read_csv] + [NOM-EXT] csv/txt/tsv/xlsx."""

    def run(self, ctx: SpectrumContext, params: NomLoadParams) -> StepResult:
        name = params.name or ctx.name
        spec = NomSpectrum.read_table(
            ctx.source,
            sep=params.sep,
            sheet=params.sheet,
            engine=params.engine,
            auto_mapper=params.auto_mapper,
            mapper=dict(params.mapper) or None,
            ignore_columns=list(params.ignore_columns) or None,
            take_columns=list(params.take_columns) or None,
            take_only_mz=params.take_only_mz,
            intens_min=params.intens_min,
            intens_max=params.intens_max,
            mass_min=params.mass_min,
            mass_max=params.mass_max,
            assign_mark=params.assign_mark,
            metadata={"name": name},
        )
        ctx.nom = spec
        ctx.meta["nom_name"] = name
        ctx.meta["nom_n_points"] = int(len(spec.table))
        return StepResult(output=spec, metrics={
            "points": int(len(spec.table)),
            "columns": len(spec.table.columns),
            "mass_min": float(spec.table["mass"].min()) if len(spec.table) else None,
            "mass_max": float(spec.table["mass"].max()) if len(spec.table) else None,
        })


class NomExportRunner:
    """[NOM-SRC: spectrum.py:168-223 Spectrum.to_csv/to_json]"""

    def run(self, ctx: SpectrumContext, params: NomExportParams) -> StepResult:
        spec = _nom(ctx)
        base = params.basename or ctx.meta.get("nom_name") or ctx.name
        out = Path(params.out_dir or ctx.meta.get("nom_export_dir") or (Path(ctx.source).parent / "nom_export"))
        (out / "peaks").mkdir(parents=True, exist_ok=True)
        (out / "formulas").mkdir(parents=True, exist_ok=True)
        artifacts = []
        files = []

        if params.write_csv:
            p = out / "peaks" / f"{base}.csv"
            spec.to_csv(str(p))
            artifacts.append(Artifact(kind="nom_peaks_csv", path=str(p), sha256=hash_file(p),
                                      rows=int(len(spec.table))))
            files.append(str(p))
        if params.write_json:
            p = out / "peaks" / f"{base}.json"
            spec.to_json(str(p))
            artifacts.append(Artifact(kind="nom_peaks_json", path=str(p), sha256=hash_file(p),
                                      rows=int(len(spec.table))))
            files.append(str(p))
        if params.write_assigned_csv and "assign" in spec.table:
            assigned = spec.table.loc[spec.table["assign"] == True]  # noqa: E712
            p = out / "formulas" / f"{base}.csv"
            assigned.to_csv(p, index=False)
            artifacts.append(Artifact(kind="nom_formulas_csv", path=str(p), sha256=hash_file(p),
                                      rows=int(len(assigned))))
            files.append(str(p))

        return StepResult(output={"files": files}, metrics={"files": len(files),
                                                           "rows": int(len(spec.table))})


class NomNoiseFilterRunner:
    """[NOM-SRC: spectrum.py:425-484 Spectrum.noise_filter]"""

    def run(self, ctx: SpectrumContext, params: NomNoiseFilterParams) -> StepResult:
        spec = _nom(ctx).noise_filter(force=params.force, intensity=params.intensity,
                                      quantile=params.quantile)
        ctx.nom = spec
        return StepResult(output=spec, metrics={"points": int(len(spec.table)),
                                               "force": float(params.force)})


class NomAssignRunner:
    """[NOM-SRC: spectrum.py:272-401 Spectrum.assign]"""

    def run(self, ctx: SpectrumContext, params: NomAssignParams) -> StepResult:
        spec = _nom(ctx).assign(
            brutto_dict=params.brutto_dict,
            rel_error=params.rel_error,
            abs_error=params.abs_error,
            sign=params.sign,
            mass_min=params.mass_min,
            mass_max=params.mass_max,
            intensity_min=params.intensity_min,
            intensity_max=params.intensity_max,
            charge_max=params.charge_max,
        )
        ctx.nom = spec
        ctx.meta["nom_assign_params"] = params.model_dump()
        ctx.meta["nom_assign_tol_ppm"] = (params.rel_error if params.abs_error is None else None)
        n = _assigned(spec)
        return StepResult(output=spec, metrics={
            "assigned": n,
            "assigned_fraction": (n / len(spec.table)) if len(spec.table) else 0.0,
            "assign_tol_ppm": params.rel_error,
            "charge_max": int(params.charge_max),
        })


class NomDropUnassignedRunner:
    """[NOM-SRC: spectrum.py:486-506 Spectrum.drop_unassigned]"""

    def run(self, ctx: SpectrumContext, params: NomBasicParams) -> StepResult:
        spec = _nom(ctx)
        before = len(spec.table)
        spec = spec.drop_unassigned()
        ctx.nom = spec
        return StepResult(output=spec, metrics={"dropped": int(before - len(spec.table)),
                                               "kept": int(len(spec.table))})


class NomMergeDuplicatesRunner:
    """[NOM-SRC: spectrum.py:508-522 Spectrum.merge_duplicates]"""

    def run(self, ctx: SpectrumContext, params: NomBasicParams) -> StepResult:
        spec = _nom(ctx)
        before = len(spec.table)
        spec = spec.merge_duplicates()
        ctx.nom = spec
        return StepResult(output=spec, metrics={"merged": int(before - len(spec.table)),
                                               "kept": int(len(spec.table))})


class NomFilterByC13Runner:
    """[NOM-SRC: spectrum.py:524-573 Spectrum.filter_by_C13]"""

    def run(self, ctx: SpectrumContext, params: NomC13Params) -> StepResult:
        spec = _nom(ctx)
        before = len(spec.table)
        spec = spec.filter_by_C13(rel_error=params.rel_error, remove=params.remove)
        ctx.nom = spec
        n_c13 = int(spec.table["C13_peak"].sum()) if "C13_peak" in spec.table else 0
        return StepResult(output=spec, metrics={"c13_peaks": n_c13,
                                               "removed": int(before - len(spec.table))})


class NomNormalizeRunner:
    """[NOM-SRC: spectrum.py:575-606 Spectrum.normalize]"""

    def run(self, ctx: SpectrumContext, params: NomNormalizeParams) -> StepResult:
        spec = _nom(ctx).normalize(how=params.how)
        ctx.nom = spec
        total = float(spec.table["intensity"].sum()) if len(spec.table) else 0.0
        return StepResult(output=spec, metrics={"intensity_sum": total})


class NomMergeIsotopesRunner:
    """[NOM-SRC: spectrum.py:608-635 Spectrum.merge_isotopes]"""

    def run(self, ctx: SpectrumContext, params: NomBasicParams) -> StepResult:
        spec = _nom(ctx)
        before = list(spec.table.columns)
        spec = spec.merge_isotopes()
        ctx.nom = spec
        return StepResult(output=spec, metrics={"columns_before": len(before),
                                               "columns_after": len(spec.table.columns)})


class NomCalcMassRunner:
    """[NOM-SRC: spectrum.py:651-676 Spectrum.calc_mass]"""

    def run(self, ctx: SpectrumContext, params: NomBasicParams) -> StepResult:
        spec = _nom(ctx).calc_mass()
        ctx.nom = spec
        n = int(spec.table["calc_mass"].notna().sum()) if "calc_mass" in spec.table else 0
        return StepResult(output=spec, metrics={"calc_mass": n})


class NomCalcErrorRunner:
    """[NOM-SRC: spectrum.py:703-747 Spectrum.calc_error]"""

    def run(self, ctx: SpectrumContext, params: NomCalcErrorParams) -> StepResult:
        spec = _nom(ctx).calc_error(sign=params.sign)
        ctx.nom = spec
        r = pd.to_numeric(spec.table.get("rel_error"), errors="coerce").dropna() \
            if "rel_error" in spec.table else pd.Series(dtype=float)
        return StepResult(output=spec, metrics={
            "rms_ppm": float(np.sqrt(np.mean(r ** 2))) if len(r) else None,
            "median_ppm": float(np.median(r)) if len(r) else None,
            "max_abs_ppm": float(np.max(np.abs(r))) if len(r) else None,
        })


class NomErrorTableRunner:
    """[NOM-SRC: recal.py:114-413 ErrorTable] карта ошибок без применения."""

    def run(self, ctx: SpectrumContext, params: NomRecalParams) -> StepResult:
        et = _error_table(ctx, params)
        ctx.meta["nom_error_table"] = et.table
        ctx.meta["nom_calibration"] = {
            "method": params.method,
            "ppm_min": float(et.table["ppm"].min()),
            "ppm_max": float(et.table["ppm"].max()),
            "ppm_median": float(et.table["ppm"].median()),
            "bins": int(len(et.table)),
            "applied": False,
        }
        return StepResult(output=et.table, metrics=_finite({
            "ppm_min": et.table["ppm"].min(), "ppm_max": et.table["ppm"].max(),
            "ppm_median": et.table["ppm"].median(), "bins": len(et.table)}))


class NomRecalibrateRunner:
    """[NOM-SRC: recal.py:30-91 recallibrate] применить карту ошибок."""

    def run(self, ctx: SpectrumContext, params: NomRecalParams) -> StepResult:
        table = ctx.meta.get("nom_error_table")
        et = ErrorTable(table) if table is not None else _error_table(ctx, params)
        spec = recallibrate(_nom(ctx), error_table=et, how=params.method,
                            mode=params.mode, draw=False)
        if params.reassign:
            spec = spec.assign(**params.assign_params.model_dump())
        ctx.nom = spec
        ctx.meta["nom_error_table"] = et.table
        calib = dict(ctx.meta.get("nom_calibration") or {})
        calib.update({"method": params.method, "applied": True, "reassign": bool(params.reassign),
                      "ppm_median": float(et.table["ppm"].median())})
        ctx.meta["nom_calibration"] = calib
        return StepResult(output=spec, metrics=_finite({
            "assigned": _assigned(spec), "ppm_median": et.table["ppm"].median(),
            "bins": len(et.table)}))


class NomCalcAllRunner:
    """[NOM-SRC: spectrum.py:1696-1721 Spectrum.calc_all_metrics]"""

    def run(self, ctx: SpectrumContext, params: NomDescriptorsParams) -> StepResult:
        spec = _nom(ctx).calc_all_metrics()
        ctx.nom = spec
        return StepResult(output=spec, metrics={"columns": len(spec.table.columns),
                                               "assigned": _assigned(spec)})


class _NomDescriptorRunner:
    """Общая обёртка одиночного дескриптора [NOM-SRC: spectrum.py:1004-1302]."""

    method = ""

    def run(self, ctx: SpectrumContext, params: NomDescriptorsParams) -> StepResult:
        spec = getattr(_nom(ctx), self.method)()
        ctx.nom = spec
        return StepResult(output=spec, metrics={"columns": len(spec.table.columns)})


def _descriptor(name: str, method: str, doc: str):
    cls = type(name, (_NomDescriptorRunner,), {"method": method, "__doc__": doc})
    return cls


NomDbeRunner = _descriptor("NomDbeRunner", "dbe", "[NOM-SRC: spectrum.py:1159-1182 dbe]")
NomDbeORunner = _descriptor("NomDbeORunner", "dbe_o", "[NOM-SRC: spectrum.py:1184-1202 dbe_o]")
NomDbeOCRunner = _descriptor("NomDbeOCRunner", "dbe_oc", "[NOM-SRC: spectrum.py:1204-1222 dbe_oc]")
NomDbeAIRunner = _descriptor("NomDbeAIRunner", "dbe_ai", "[NOM-SRC: spectrum.py:1134-1157 dbe_ai]")
NomCaiRunner = _descriptor("NomCaiRunner", "cai", "[NOM-SRC: spectrum.py:1109-1132 cai]")
NomAiRunner = _descriptor("NomAiRunner", "ai", "[NOM-SRC: spectrum.py:1076-1107 ai]")
NomCramRunner = _descriptor("NomCramRunner", "cram", "[NOM-SRC: spectrum.py:1038-1074 cram]")
NomHcOcRunner = _descriptor("NomHcOcRunner", "hc_oc", "[NOM-SRC: spectrum.py:1224-1243 hc_oc]")
NomKendrickRunner = _descriptor("NomKendrickRunner", "kendrick", "[NOM-SRC: spectrum.py:1245-1264 kendrick]")
NomNoscRunner = _descriptor("NomNoscRunner", "nosc", "[NOM-SRC: spectrum.py:1266-1302 nosc]")
NomBruttoRunner = _descriptor("NomBruttoRunner", "brutto", "[NOM-SRC: spectrum.py:1004-1036 brutto]")


class NomMolClassRunner:
    """[NOM-SRC: spectrum.py:1304-1414 Spectrum.mol_class]"""

    def run(self, ctx: SpectrumContext, params: NomMolClassParams) -> StepResult:
        spec = _nom(ctx).mol_class(how=params.how)
        ctx.nom = spec
        return StepResult(output=spec, metrics={"columns": len(spec.table.columns)})


class NomMolMetricsRunner:
    """[NOM-SRC: spectrum.py:1645-1694 Spectrum.get_mol_metrics]"""

    def run(self, ctx: SpectrumContext, params: NomMetricsParams) -> StepResult:
        spec = _nom(ctx)
        metrics = list(params.metrics) or None
        df = spec.get_mol_metrics(metrics=metrics, func=params.func)
        ctx.meta["nom_metrics"] = df
        values = dict(zip(df["metric"].astype(str), df["value"]))
        ctx.meta["nom_descriptors"] = _finite(values)
        return StepResult(output=df, metrics=_finite(values))


class NomMolDensityRunner:
    """[NOM-SRC: spectrum.py:1416-1487 Spectrum.get_mol_class]"""

    def run(self, ctx: SpectrumContext, params: NomDensityParams) -> StepResult:
        df = _nom(ctx).get_mol_class(how_average=params.how_average, how=params.how)
        ctx.meta["nom_classes"] = df
        values = dict(zip(df["class"].astype(str), df["density"]))
        return StepResult(output=df, metrics=_finite(values))


class NomVkSquaresRunner:
    """[NOM-SRC: spectrum.py:1564-1643 Spectrum.get_squares_vk]"""

    def run(self, ctx: SpectrumContext, params: NomSquaresParams) -> StepResult:
        df = _nom(ctx).get_squares_vk(how_average=params.how_average)
        ctx.meta["nom_squares"] = df
        values = {f"square_{int(s):02d}": v for s, v in zip(df["square"], df["value"])}
        return StepResult(output=df, metrics=_finite(values))


class NomDbeVsORunner:
    """[NOM-SRC: spectrum.py:1489-1562 Spectrum.get_dbe_vs_o]

    Отличие от оригинала: если точек для подгонки нет (узкий диапазон O или
    пустая таблица), стадия не валит прогон, а пишет ошибку в
    ``ctx.meta['nom_dbe_vs_o']`` — в NOMspectra ``curve_fit`` здесь падает.
    """

    def run(self, ctx: SpectrumContext, params: NomDbeVsOParams) -> StepResult:
        try:
            a, b = _nom(ctx).get_dbe_vs_o(olim=params.olim, draw=False)
        except Exception as exc:  # noqa: BLE001
            out = {"error": f"{type(exc).__name__}: {exc}"}
            ctx.meta["nom_dbe_vs_o"] = out
            return StepResult(output=out, metrics={})
        out = {"a": float(a), "b": float(b)}
        ctx.meta["nom_dbe_vs_o"] = out
        return StepResult(output=out, metrics=_finite(out))


class NomTmdsCalcRunner:
    """[NOM-SRC: diff.py:189-271 Tmds.calc]"""

    def run(self, ctx: SpectrumContext, params: NomTmdsCalcParams) -> StepResult:
        other = NomSpectrum.read_csv(params.other) if params.other else None
        tmds = Tmds(spec=_nom(ctx)).calc(other=other, p=params.p, wide=params.wide,
                                         C13_filter=params.c13_filter)
        ctx.meta["nom_tmds"] = tmds
        return StepResult(output=tmds, metrics={
            "n_mass_diff": int(len(tmds.table)), "p": float(params.p),
            "wide": int(params.wide), "c13_filter": bool(params.c13_filter)})


class NomTmdsAssignRunner:
    """[NOM-SRC: diff.py:304-349 Tmds.assign]"""

    def run(self, ctx: SpectrumContext, params: NomTmdsAssignParams) -> StepResult:
        tmds = _tmds(ctx)
        if not len(tmds.table):
            raise RuntimeError("TMDS пуст: уменьшите p в tmds/nom_tmds_calc "
                               "или используйте c13_filter=False")
        tmds = tmds.assign(error=params.error, brutto_dict=params.brutto_dict,
                           max_num=params.max_num)
        tmds = tmds.calc_mass()
        ctx.meta["nom_tmds"] = tmds
        return StepResult(output=tmds, metrics={
            "n_mass_diff": int(len(tmds.table)),
            "assigned": _assigned(tmds)})


class NomTmdsBruttoRunner:
    """[NOM-SRC: diff.py:273-302 Tmds.calc_by_brutto]"""

    def run(self, ctx: SpectrumContext, params: NomTmdsBruttoParams) -> StepResult:
        tmds = _tmds(ctx).calc_by_brutto()
        ctx.meta["nom_tmds"] = tmds
        return StepResult(output=tmds, metrics={"n_mass_diff": int(len(tmds.table))})


class NomAssignByTmdsRunner:
    """[NOM-SRC: diff.py:30-144 assign_by_tmds]"""

    def run(self, ctx: SpectrumContext, params: NomAssignByTmdsParams) -> StepResult:
        spec = _nom(ctx)
        before = _assigned(spec)
        tmds = ctx.meta.get("nom_tmds") if params.reuse_tmds else None
        if tmds is not None and not len(tmds.table):
            raise RuntimeError("TMDS пуст: уменьшите p в tmds/nom_tmds_calc")
        spec = assign_by_tmds(spec, tmds_spec=tmds, tmds_brutto_dict=params.tmds_brutto_dict,
                              rel_error=params.rel_error, p=params.p, max_num=params.max_num,
                              C13_filter=params.c13_filter)
        ctx.nom = spec
        after = _assigned(spec)
        return StepResult(output=spec, metrics={"assigned_before": before, "assigned_after": after,
                                               "gained": after - before})


class NomSetOpRunner:
    """[NOM-SRC: spectrum.py:753-936 __or__/__and__/__sub__/__xor__/intens_sub]"""

    def run(self, ctx: SpectrumContext, params: NomSetOpParams) -> StepResult:
        spec = _nom(ctx)
        other = NomSpectrum.read_csv(params.other)
        if params.op == "or":
            res = spec | other
        elif params.op == "and":
            res = spec & other
        elif params.op == "sub":
            res = spec - other
        elif params.op == "xor":
            res = spec ^ other
        elif params.op == "intens_sub":
            res = spec.intens_sub(other)
        else:  # pragma: no cover - Literal уже проверил
            raise ValueError(params.op)
        ctx.nom = res
        ctx.meta["nom_compare"] = {"op": params.op, "other": params.other,
                                   "n_result": int(len(res.table))}
        return StepResult(output=res, metrics={"op": params.op, "rows": int(len(res.table))})


class NomSimilarityRunner:
    """[NOM-SRC: spectrum.py:938-998 Spectrum.simmilarity]"""

    def run(self, ctx: SpectrumContext, params: NomSimilarityParams) -> StepResult:
        other = NomSpectrum.read_csv(params.other)
        value = float(_nom(ctx).simmilarity(other, mode=params.mode))
        out = {"mode": params.mode, "value": value, "other": params.other}
        ctx.meta["nom_similarity"] = out
        return StepResult(output=out, metrics={"similarity": value})


class NomFiguresRunner:
    """[NOM-SRC: draw.py:30-478] PNG-артефакты."""

    def run(self, ctx: SpectrumContext, params: NomPlotParams) -> StepResult:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        spec = _nom(ctx)
        out = Path(params.out_dir or ctx.meta.get("nom_export_dir") or
                   (Path(ctx.source).parent / "figures"))
        out.mkdir(parents=True, exist_ok=True)
        base = ctx.meta.get("nom_name") or ctx.name
        plot_spec = spec
        if any(f in ("vk", "density_2d") for f in params.figures):
            if "H/C" not in plot_spec.table or "O/C" not in plot_spec.table:
                plot_spec = plot_spec.hc_oc() if "assign" in plot_spec.table else plot_spec

        artifacts = []
        files = []
        failed = {}
        for fig_name in params.figures:
            try:
                plt.close("all")
                if fig_name == "spectrum":
                    nom_draw.spectrum(plot_spec)
                elif fig_name == "vk":
                    nom_draw.vk(plot_spec)
                elif fig_name == "error":
                    nom_draw.show_error(plot_spec)
                elif fig_name == "scatter":
                    nom_draw.scatter(plot_spec, x=params.x or "O/C", y=params.y or "H/C")
                elif fig_name == "density":
                    nom_draw.density(plot_spec, col=params.x or "H/C")
                elif fig_name == "density_2d":
                    nom_draw.density_2D(plot_spec, x=params.x or "O/C", y=params.y or "H/C")
                p = out / f"{base}_{fig_name}.png"
                plt.gcf().savefig(p, dpi=params.dpi, bbox_inches="tight")
                artifacts.append(Artifact(kind="nom_figure", path=str(p), sha256=hash_file(p)))
                files.append(str(p))
            except Exception as exc:  # noqa: BLE001 — сбой одного рисунка не валит стадию
                failed[fig_name] = f"{type(exc).__name__}: {exc}"
            finally:
                plt.close("all")

        return StepResult(output={"figures": files, "failed": failed},
                          metrics={"figures": len(files), "failed": len(failed)},
                          artifacts=artifacts)


NOM_RUNNERS: Dict[tuple, Type] = {
    ("load", "nom_table"): NomLoadRunner,
    ("export", "nom_table"): NomExportRunner,
    ("noise", "nom_noise_filter"): NomNoiseFilterRunner,
    ("assign", "nom_assign"): NomAssignRunner,
    ("cleanup", "nom_drop_unassigned"): NomDropUnassignedRunner,
    ("merge", "nom_merge_duplicates"): NomMergeDuplicatesRunner,
    ("isotopes", "nom_filter_by_c13"): NomFilterByC13Runner,
    ("normalize", "nom_normalize"): NomNormalizeRunner,
    ("elements", "nom_merge_isotopes"): NomMergeIsotopesRunner,
    ("calc", "nom_calc_mass"): NomCalcMassRunner,
    ("calc", "nom_calc_error"): NomCalcErrorRunner,
    ("calibrate", "nom_error_table"): NomErrorTableRunner,
    ("calibrate", "nom_recalibrate"): NomRecalibrateRunner,
    ("descriptors", "nom_calc_all"): NomCalcAllRunner,
    ("descriptors", "nom_dbe"): NomDbeRunner,
    ("descriptors", "nom_dbe_o"): NomDbeORunner,
    ("descriptors", "nom_dbe_oc"): NomDbeOCRunner,
    ("descriptors", "nom_dbe_ai"): NomDbeAIRunner,
    ("descriptors", "nom_cai"): NomCaiRunner,
    ("descriptors", "nom_ai"): NomAiRunner,
    ("descriptors", "nom_cram"): NomCramRunner,
    ("descriptors", "nom_hc_oc"): NomHcOcRunner,
    ("descriptors", "nom_kendrick"): NomKendrickRunner,
    ("descriptors", "nom_nosc"): NomNoscRunner,
    ("descriptors", "nom_brutto"): NomBruttoRunner,
    ("descriptors", "nom_mol_class"): NomMolClassRunner,
    ("metrics", "nom_mol_metrics"): NomMolMetricsRunner,
    ("metrics", "nom_mol_density"): NomMolDensityRunner,
    ("metrics", "nom_vk_squares"): NomVkSquaresRunner,
    ("metrics", "nom_dbe_vs_o"): NomDbeVsORunner,
    ("tmds", "nom_tmds_calc"): NomTmdsCalcRunner,
    ("tmds", "nom_tmds_assign"): NomTmdsAssignRunner,
    ("tmds", "nom_tmds_brutto"): NomTmdsBruttoRunner,
    ("tmds", "nom_assign_by_tmds"): NomAssignByTmdsRunner,
    ("compare", "nom_set_op"): NomSetOpRunner,
    ("compare", "nom_similarity"): NomSimilarityRunner,
    ("plot", "nom_figures"): NomFiguresRunner,
}


def nom_runner_cards() -> tuple:
    return tuple(replace(card, runner=NOM_RUNNERS[(card.stage, card.id)])
                 if (card.stage, card.id) in NOM_RUNNERS else card for card in NOM_CARDS)


def load_nom_runners(registry) -> int:
    """Заменить metadata-карточки NOMspectra на карточки с runner."""
    n = 0
    for card in nom_runner_cards():
        registry.remove(card.key)
        registry.add(card)
        n += 1
    return n
