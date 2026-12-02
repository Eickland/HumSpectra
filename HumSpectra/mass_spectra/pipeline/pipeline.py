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
    T, F, spec = ctx.table, ctx.formulas, ctx.spectrum
    if T is None or F is None or spec is None:
        raise RuntimeError("pipeline incomplete: table/formulas/spectrum missing")
    report = ctx.calibration.report if (ctx.calibration and ctx.calibration.report) else None
    sigma = ctx.meta.get("sigma_ppm")
    tol = ctx.meta.get("assign_tol_ppm")
    values = ctx.meta.get("noise_values")
    noise_ratio = float(np.max(values) / np.min(values)) if values is not None and len(values) else None
    a = T[T["assigned"]]
    kids13 = set(T.loc[T["isotope"] == "13C", "parent"])
    vis = F if len(F) == 0 else T[T["final"]]
    visible = (vis[0.0107 * vis["C"] * vis["intensity"] >= 8 * vis["noise"]]
               if len(vis) else vis)
    return dict(
        sample=ctx.name, file=ctx.source, scans=int(ctx.meta.get("n_scans", 1)),
        points=int(len(spec.mz)), peaks=int(len(T)), noise_ratio_max_min=noise_ratio,
        calibration=report,
        sigma_strong_ppm=None if sigma is None or not np.isfinite(sigma) else float(sigma),
        n_strong=int(ctx.meta.get("n_strong", 0)), assign_tol_ppm=float(tol),
        assigned=int(T["assigned"].sum()), iso13C=int((T["isotope"] == "13C").sum()),
        iso34S=int((T["isotope"] == "34S").sum()),
        duplicate=int(T["duplicate_formula"].sum()),
        removed_filters=int((a["assigned"] & ~a["passes_filters"]).sum()),
        removed_blank=int((a["passes_filters"] & a["in_blank"]).sum()),
        removed_list=int((a["passes_filters"] & (a["contaminant"] != "")).sum()),
        removed_polyether=int((a["passes_filters"] & a["polyether_series"]).sum()),
        final=int(len(F)),
        final_err_rms_ppm=float(np.sqrt(np.mean(F["err_ppm"] ** 2))) if len(F) else None,
        final_13C_confirmed_pct=(float(100 * np.mean([i in kids13 for i in visible.index]))
                                 if len(visible) else None),
        quality=quality_override or _quality(report, sigma, tol, poor_sigma=poor_sigma),
        descriptors=sample_descriptors(F),
        params=params_override if params_override is not None else config.to_dict(),
        contract=contract_schema(),
        provenance=rec.provenance_block(),
    )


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
    prev_hash = src_hash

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
                db.finish_run(run_id, "failed")
            raise e
        out_hash = _hash_output(result.output)
        rec.add_step(step.stage, step.algorithm, step.version, step.params,
                     spectrum_id=spectrum_id, input_hash=prev_hash, output_hash=out_hash,
                     duration_s=time.perf_counter() - t0, metrics=result.metrics,
                     status="ok", artifacts=result.artifacts)
        prev_hash = out_hash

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
