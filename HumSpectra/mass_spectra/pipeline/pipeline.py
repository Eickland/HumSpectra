"""Мини-пайплайн classic_2026 поверх стадий и запись провенанса (этап 1.5)."""
from __future__ import annotations

import hashlib
import os
import platform
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .contracts import contract_schema
from .core.config import ResolvedConfig
from .core.context import SpectrumContext
from .core.data import Spectrum
from .core.hashing import hash_array, hash_file, hash_frame, hash_obj
from .core.provenance import Recorder
from .core.registry import Registry
from .descriptors import sample_descriptors


def _package_version() -> str:
    try:
        from importlib.metadata import version
        return version("HumSpectra")
    except Exception:  # noqa: BLE001
        return "dev"


def _env() -> Dict[str, str]:
    import pyopenms
    return {
        "package_version": _package_version(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyopenms": pyopenms.__version__,
        "host": socket.gethostname(),
        "user": os.getenv("USERNAME") or os.getenv("USER") or "",
    }


def source_hash(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return hash_file(p)
    h = hashlib.sha256()
    for f in sorted(p.rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(p)).encode("utf-8"))
            h.update(bytes.fromhex(hash_file(f)))
    return h.hexdigest()


def _hash_output(obj: Any) -> str:
    if hasattr(obj, "sha256") and callable(getattr(obj, "sha256")):
        return obj.sha256()
    if isinstance(obj, pd.DataFrame):
        return hash_frame(obj)
    if isinstance(obj, np.ndarray):
        return hash_array(obj)
    return hash_obj(obj)


def _quality(report: Optional[dict], sigma, tol, poor_sigma: float = 0.5,
             tol_min: float = 0.5) -> str:
    if report is None or (sigma is not None and np.isfinite(sigma) and sigma > poor_sigma):
        return "poor"
    return "reduced mass accuracy" if tol > tol_min else "good"


def build_qc(ctx: SpectrumContext, config: ResolvedConfig, rec: Recorder,
             params_override: Optional[Dict[str, Any]] = None,
             poor_sigma: float = 0.5,
             quality_override: Optional[str] = None) -> Dict[str, Any]:
    """QC по таблице/формулам. Колонки необязательных стадий учитываются, если есть.

    [STAGE-DEPS] Пайплайн может быть короче classic_2026 (например, без
    ``isotopes`` или ``cleanup``): счётчики отсутствующих стадий пишутся нулями,
    а не падают с ``KeyError``. ``table``/``formulas``/``spectrum`` обязательны —
    это финальный контракт ``run_spectrum``.
    """
    T, F, spec = ctx.table, ctx.formulas, ctx.spectrum
    if T is None or F is None or spec is None:
        raise RuntimeError("pipeline incomplete: table/formulas/spectrum missing")
    report = ctx.calibration.report if (ctx.calibration and ctx.calibration.report) else None
    sigma = ctx.meta.get("sigma_ppm")
    tol = ctx.meta.get("assign_tol_ppm")
    values = ctx.meta.get("noise_values")
    noise_ratio = float(np.max(values) / np.min(values)) if values is not None and len(values) else None

    assigned_mask = (T["assigned"] if "assigned" in T.columns
                     else pd.Series(False, index=T.index))
    a = T[assigned_mask]
    charges = (T["charge"] if "charge" in T.columns
               else pd.Series(1, index=T.index))
    charges = pd.to_numeric(charges, errors="coerce").fillna(0).astype(int)
    multi_charge = int((assigned_mask & (charges > 1)).sum())
    charge_counts = {str(int(z)): int(n) for z, n in
                     charges[assigned_mask].value_counts().sort_index().items()}
    kids13 = (set(T.loc[T["isotope"] == "13C", "parent"])
              if {"isotope", "parent"} <= set(T.columns) else set())
    if "final" in T.columns:
        vis = T[T["final"]]
    elif len(F):
        vis = F
    else:
        vis = T.iloc[0:0]
    if len(vis) and {"C", "intensity", "noise"} <= set(vis.columns):
        visible = vis[0.0107 * vis["C"] * vis["intensity"] >= 8 * vis["noise"]]
    else:
        visible = vis.iloc[0:0]

    def _count(col: str, value: bool = True) -> int:
        return int((T[col] == value).sum()) if col in T.columns else 0

    def _mask_sum(mask: pd.Series) -> int:
        return int(mask.sum()) if len(mask) else 0

    need_filters = {"assigned", "passes_filters"} <= set(T.columns)
    removed_filters = _mask_sum(a["assigned"] & ~a["passes_filters"]) if need_filters else 0
    removed_blank = (_mask_sum(a["passes_filters"] & a["in_blank"])
                     if {"passes_filters", "in_blank"} <= set(T.columns) else 0)
    removed_list = (_mask_sum(a["passes_filters"] & (a["contaminant"] != ""))
                    if {"passes_filters", "contaminant"} <= set(T.columns) else 0)
    removed_polyether = (_mask_sum(a["passes_filters"] & a["polyether_series"])
                         if {"passes_filters", "polyether_series"} <= set(T.columns) else 0)

    steps = [f"{s.stage}.{s.algorithm}" for s in config.enabled_steps()]
    nom_summary: Dict[str, Any] = {}
    if len(F):
        for col in ("AI_nom", "CRAM_nom", "Ke", "KMD"):
            if col in F.columns:
                values = pd.to_numeric(F[col], errors="coerce")
                if values.notna().any():
                    nom_summary[f"mean_{col}"] = float(values.mean())
        if "class_nom" in F.columns:
            nom_summary["classes"] = {str(k): int(v)
                                      for k, v in F["class_nom"].value_counts().items()}
    return dict(
        sample=ctx.name, file=ctx.source, scans=int(ctx.meta.get("n_scans", 1)),
        points=int(len(spec.mz)), peaks=int(len(T)), noise_ratio_max_min=noise_ratio,
        calibration=report,
        sigma_strong_ppm=None if sigma is None or not np.isfinite(sigma) else float(sigma),
        n_strong=int(ctx.meta.get("n_strong", 0)),
        assign_tol_ppm=float(tol) if tol is not None else 0.5,
        assigned=int(assigned_mask.sum()),
        n_multi_charge=multi_charge,
        charge_states=charge_counts,
        iso13C=int((T["isotope"] == "13C").sum()) if "isotope" in T.columns else 0,
        iso34S=int((T["isotope"] == "34S").sum()) if "isotope" in T.columns else 0,
        duplicate=_count("duplicate_formula"),
        removed_filters=removed_filters,
        removed_blank=removed_blank,
        removed_list=removed_list,
        removed_polyether=removed_polyether,
        final=int(len(F)),
        final_err_rms_ppm=(float(np.sqrt(np.mean(F["err_ppm"] ** 2)))
                           if len(F) and "err_ppm" in F.columns else None),
        final_13C_confirmed_pct=(float(100 * np.mean([i in kids13 for i in visible.index]))
                                 if len(visible) else None),
        quality=quality_override or _quality(report, sigma, tol, poor_sigma=poor_sigma),
        descriptors=sample_descriptors(F),
        nom_descriptors=nom_summary or None,
        steps=steps,
        n_steps=len(steps),
        **({"tmds": ctx.meta["tmds_report"]} if "tmds_report" in ctx.meta else {}),
        params=params_override if params_override is not None else config.to_dict(),
        contract=contract_schema(),
        provenance=rec.provenance_block(),
    )


def execute_steps(ctx: SpectrumContext, config: ResolvedConfig, registry: Registry,
                  rec: Recorder, spectrum_id: str, input_hash: str, db=None) -> str:
    """Выполнить включённые шаги конфига; вернуть хэш выхода последнего шага.

    Общий двигатель стадий для ``run_spectrum`` (FT-ICR MS профиль) и
    ``nomspectra.run.run_nom_spectrum`` (таблицы пиков NOMspectra): каждый шаг
    пишется в провенанс, при ошибке — запись ``failed`` и повторный raise.
    """
    prev_hash = input_hash
    run_id = rec.run.run_id if rec.run is not None else None
    for step in config.enabled_steps():
        card = registry.get(step.stage, step.algorithm, step.version)
        if card.runner is None:
            raise RuntimeError(f"no runner for {step.stage}.{step.algorithm}")
        params = card.params_model.model_validate(step.params)
        runner = card.runner() if isinstance(card.runner, type) else card.runner
        t0 = time.perf_counter()
        try:
            result = runner.run(ctx, params)
        except Exception as e:  # noqa: BLE001
            import traceback
            rec.add_step(step.stage, step.algorithm, step.version, step.params,
                         spectrum_id=spectrum_id, input_hash=prev_hash, status="failed",
                         duration_s=time.perf_counter() - t0, error=traceback.format_exc())
            if db is not None:
                rec.flush(db)
                if run_id is not None:
                    db.finish_run(run_id, "failed")
            raise e
        out_hash = _hash_output(result.output)
        rec.add_step(step.stage, step.algorithm, step.version, step.params,
                     spectrum_id=spectrum_id, input_hash=prev_hash, output_hash=out_hash,
                     duration_s=time.perf_counter() - t0, metrics=result.metrics,
                     status="ok", artifacts=result.artifacts)
        prev_hash = out_hash
    return prev_hash


def run_spectrum(source: str, config: ResolvedConfig, registry: Registry,
                 db=None, name: Optional[str] = None,
                 blank_formulas: Optional[Set[str]] = None,
                 run_id: Optional[str] = None, env: Optional[Dict[str, str]] = None,
                 mzml_dir: Optional[str] = None,
                 tic_per_scan: Optional[float] = None,
                 use_baf_tic: bool = False,
                 load_model: Optional[Dict[str, Any]] = None,
                 reference_mz: Optional[np.ndarray] = None,
                 reference_model=None,
                 project_id: Optional[str] = None,
                 experiment_id: Optional[str] = None,
                 sample_id: Optional[str] = None,
                 params_override: Optional[Dict[str, Any]] = None,
                 poor_sigma: float = 0.5,
                 quality_override: Optional[str] = None,
                 return_recorder: bool = False):
    """Прогнать один спектр через стадии recipe и (опционально) записать провенанс."""
    name = name or Path(source).stem
    run_id = run_id or uuid.uuid4().hex
    env = {**_env(), **(env or {})}
    rec = Recorder()
    rec.begin_run(run_id, config.recipe, config.to_dict(), config.config_hash,
                  project_id=project_id, experiment_id=experiment_id, **env)
    src_hash = source_hash(source)
    spectrum_id = f"{run_id}:{name}:{src_hash[:16]}"
    sp_rec = rec.add_spectrum(spectrum_id, name, sample_id=sample_id,
                              source_path=str(source),
                              source_format=Path(source).suffix.lower(),
                              source_sha256=src_hash)
    ctx = SpectrumContext(source=str(source), name=name, blank_formulas=blank_formulas)
    if mzml_dir:
        ctx.meta["mzml_dir"] = str(mzml_dir)
    if tic_per_scan is not None:
        ctx.meta["tic_per_scan"] = float(tic_per_scan)
        ctx.meta["tic_source"] = "param"
    elif use_baf_tic and Path(source).suffix.lower() == ".d":
        try:
            from .baf import baf_load
            info = baf_load(str(source))
            ctx.meta["tic_per_scan"] = info["tic_per_scan"]
            ctx.meta["baf_tic"] = info["tic"]
            ctx.meta["ns"] = info["ns"]
            ctx.meta["tic_source"] = "baf_tic_per_scan"
        except Exception as e:
            ctx.meta["baf_tic_error"] = f"{type(e).__name__}: {e}"
    if load_model is not None:
        ctx.meta["load_model"] = load_model
    if reference_mz is not None:
        ctx.meta["reference_mz"] = np.asarray(reference_mz, float)
    if reference_model is not None:
        ctx.meta["reference_model"] = reference_model
    from .stages.dependencies import check_pipeline
    check_pipeline(config, kind="classic", source=source)
    execute_steps(ctx, config, registry, rec, spectrum_id, src_hash, db=db)

    if ctx.spectrum is not None:
        sp_rec.ns = int(ctx.meta.get("n_scans", 1))
        sp_rec.ms_level = 1
        sp_rec.meta = {"points": int(len(ctx.spectrum.mz)), "scans": sp_rec.ns}

    if db is not None:
        rec.flush(db)
    qc = build_qc(ctx, config, rec, params_override=params_override,
                  poor_sigma=poor_sigma, quality_override=quality_override)
    if db is not None:
        db.finish_run(run_id, "ok")
    if return_recorder:
        return ctx.table, ctx.formulas, qc, rec
    return ctx.table, ctx.formulas, qc
