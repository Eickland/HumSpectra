"""Единый pipeline NOMspectra в HumSpectra.

[NOM-PORT] ``run_nom_spectrum`` — аналог ``run_spectrum`` для рецептов из
``nomspectra``-стадий: читает таблицу пиков, проходит стадии, пишет провенанс и
QC в формате HumSpectra. ``run_nom_batch`` — обработка папки и сводные таблицы
(аналог ``SpectrumList`` из ``nomspectra/spectra.py``).

Проверка паритета с оригиналом: ``scripts/verify_nomspectra_port.py``.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..contracts import contract_schema, validate_qc
from ..core.config import ResolvedConfig
from ..core.context import SpectrumContext
from ..core.provenance import Recorder
from ..pipeline import execute_steps, source_hash
from .spectra import NomSpectrumList
from .spectrum import NomSpectrum


def _env() -> Dict[str, str]:
    env: Dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "host": socket.gethostname(),
        "user": os.getenv("USERNAME") or os.getenv("USER") or "",
    }
    try:
        from importlib.metadata import version
        env["package_version"] = version("HumSpectra")
    except Exception:  # noqa: BLE001
        env["package_version"] = "dev"
    try:
        import pyopenms  # noqa: F401
        env["pyopenms"] = pyopenms.__version__
    except Exception:  # noqa: BLE001
        pass
    return env


def _jsonable(obj: Any) -> Any:
    """Привести метаданные/QC к JSON-совместимому виду (NaN → None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if not np.isfinite(x) else x
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def _rel_error_stats(table: pd.DataFrame) -> Dict[str, Optional[float]]:
    if "rel_error" not in table:
        return {"rms_ppm": None, "median_ppm": None, "max_abs_ppm": None}
    r = pd.to_numeric(table["rel_error"], errors="coerce").dropna()
    if not len(r):
        return {"rms_ppm": None, "median_ppm": None, "max_abs_ppm": None}
    return {"rms_ppm": float(np.sqrt(np.mean(r ** 2))),
            "median_ppm": float(np.median(r)),
            "max_abs_ppm": float(np.max(np.abs(r)))}


def _quality(stats: Dict[str, Optional[float]], assigned: int) -> str:
    if assigned == 0:
        return "poor"
    rms = stats.get("rms_ppm")
    if rms is None or rms <= 1.0:
        return "good"
    if rms <= 2.0:
        return "reduced mass accuracy"
    return "poor"


def _frame_metrics(df: Optional[pd.DataFrame], key: str, value: str) -> Dict[str, float]:
    if df is None or not len(df):
        return {}
    out = {}
    for k, v in zip(df[key], df[value]):
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            out[str(k)] = x
    return out


def build_nom_qc(ctx: SpectrumContext, config: ResolvedConfig, rec: Recorder,
                 params_override: Optional[Dict[str, Any]] = None,
                 quality_override: Optional[str] = None) -> Dict[str, Any]:
    """QC в контракте HumSpectra + поля NOMspectra (metrics/classes/squares/calibration)."""
    spec: NomSpectrum = ctx.require("nom")
    T = spec.table
    n_rows = int(len(T))
    assigned = int(T["assign"].sum()) if "assign" in T else 0
    stats = _rel_error_stats(T)
    quality = quality_override or _quality(stats, assigned)
    tol = ctx.meta.get("nom_assign_tol_ppm")

    descriptors = dict(ctx.meta.get("nom_descriptors") or {})
    descriptors["n_formulas"] = assigned
    steps = [f"{s.stage}.{s.algorithm}" for s in config.enabled_steps()]

    qc: Dict[str, Any] = {
        "sample": ctx.name,
        "file": ctx.source,
        "scans": 1,
        "points": int(ctx.meta.get("nom_n_points", n_rows)),
        "peaks": n_rows,
        "assigned": assigned,
        "final": assigned,
        "quality": quality,
        "assign_tol_ppm": float(tol) if tol is not None else 0.5,
        "params": params_override if params_override is not None else config.to_dict(),
        "descriptors": _jsonable(descriptors),
        "n_formulas": assigned,
        "metrics": _jsonable(_frame_metrics(ctx.meta.get("nom_metrics"), "metric", "value")),
        "classes": _jsonable(_frame_metrics(ctx.meta.get("nom_classes"), "class", "density")),
        "squares": _jsonable(_frame_metrics(ctx.meta.get("nom_squares"), "square", "value")),
        "calibration": _jsonable(ctx.meta.get("nom_calibration")),
        "dbe_vs_o": _jsonable(ctx.meta.get("nom_dbe_vs_o")),
        "compare": _jsonable(ctx.meta.get("nom_compare")),
        "similarity": _jsonable(ctx.meta.get("nom_similarity")),
        "error": stats,
        "steps": steps,
        "n_steps": len(steps),
        "metadata": _jsonable(dict(spec.metadata)),
        "contract": contract_schema(),
        "provenance": rec.provenance_block(),
    }
    validate_qc(qc)
    return _jsonable(qc)


def run_nom_spectrum(source: Union[str, Path],
                     config: ResolvedConfig,
                     registry,
                     db=None,
                     name: Optional[str] = None,
                     export_dir: Optional[Union[str, Path]] = None,
                     run_id: Optional[str] = None,
                     extra_meta: Optional[Dict[str, Any]] = None,
                     params_override: Optional[Dict[str, Any]] = None,
                     quality_override: Optional[str] = None,
                     project_id: Optional[str] = None,
                     experiment_id: Optional[str] = None,
                     sample_id: Optional[str] = None,
                     return_recorder: bool = False):
    """Прогнать одну таблицу пиков через NOMspectra-рецепт.

    Возвращает ``(peaks_table, assigned_formulas, qc)`` — как ``run_spectrum``;
    ``peaks_table`` — полная таблица NOMspectra (``mass, intensity, assign, C, ...``),
    ``assigned_formulas`` — её подмножество с ``assign == True``.
    """
    source = str(source)
    name = name or Path(source).stem
    run_id = run_id or uuid.uuid4().hex
    rec = Recorder()
    rec.begin_run(run_id, config.recipe, config.to_dict(), config.config_hash,
                  project_id=project_id, experiment_id=experiment_id, **_env())
    src_hash = source_hash(source)
    spectrum_id = f"{run_id}:{name}:{src_hash[:16]}"
    rec.add_spectrum(spectrum_id, name, sample_id=sample_id, source_path=source,
                     source_format=Path(source).suffix.lower(), source_sha256=src_hash)

    ctx = SpectrumContext(source=source, name=name)
    if export_dir is not None:
        ctx.meta["nom_export_dir"] = str(export_dir)
    if extra_meta:
        ctx.meta.update(extra_meta)

    try:
        from ..stages.dependencies import check_pipeline
        check_pipeline(config, kind="nom", source=source)
        execute_steps(ctx, config, registry, rec, spectrum_id, src_hash, db=db)
    except Exception:
        if db is not None:
            rec.flush(db)
            db.finish_run(run_id, "failed")
        raise

    spec: Optional[NomSpectrum] = ctx.nom
    if spec is None:
        raise RuntimeError("рецепт не создал ctx.nom: начните с load/nom_table")

    qc = build_nom_qc(ctx, config, rec, params_override=params_override,
                      quality_override=quality_override)
    if db is not None:
        rec.flush(db)
        db.finish_run(run_id, "ok")

    if export_dir is not None:
        out = Path(export_dir)
        (out / "qc").mkdir(parents=True, exist_ok=True)
        (out / "qc" / f"{name}.json").write_text(
            json.dumps(qc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    T = spec.table
    F = T.loc[T["assign"] == True].reset_index(drop=True) if "assign" in T else T.iloc[0:0].copy()  # noqa: E712
    if return_recorder:
        return T, F, qc, rec
    return T, F, qc


def _collect(inputs: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    """Файлы табличных спектров: явный список или рекурсивный обход папки."""
    from ..tables import TABLE_SUFFIXES

    suffixes = {s.lower() for s in TABLE_SUFFIXES}
    if isinstance(inputs, (str, Path)):
        p = Path(inputs)
        if p.is_file():
            return [p]
        return [c for c in sorted(p.rglob("*"))
                if c.is_file() and c.suffix.lower() in suffixes and not c.name.startswith(".")]
    return [Path(x) for x in inputs]


def run_nom_batch(inputs: Union[str, Path, Sequence[Union[str, Path]]],
                  out_dir: Union[str, Path],
                  config: ResolvedConfig,
                  registry,
                  similarity_mode: Optional[str] = "cosine",
                  collection: bool = True,
                  provenance: bool = True,
                  overwrite: bool = False) -> Dict[str, pd.DataFrame]:
    """Обработать папку таблиц и собрать сводные таблицы.

    Пишет ``peaks/``, ``formulas/``, ``qc/``, ``summary_qc.csv``,
    ``summary_metrics.csv``, ``all_formulas.csv`` и (при ``collection=True``)
    ``similarity.csv``, ``mol_density.csv``, ``vk_squares.csv``.
    """
    out = Path(out_dir)
    for d in ("peaks", "formulas", "qc"):
        (out / d).mkdir(parents=True, exist_ok=True)
    db = None
    if provenance:
        from ..db import ProvenanceDB
        db = ProvenanceDB(str(out / "provenance.sqlite"))

    files = _collect(inputs)
    qcs, metrics_rows, formulas = [], [], []
    try:
        for path in files:
            name = path.stem
            qc_path = out / "qc" / f"{name}.json"
            if qc_path.exists() and not overwrite:
                continue
            T, F, qc = run_nom_spectrum(path, config, registry, db=db, name=name,
                                        export_dir=out)
            T.insert(0, "sample", name)
            T.to_csv(out / "peaks" / f"{name}.csv", index=False)
            F.insert(0, "sample", name)
            if len(F):
                formulas.append(F)
            qcs.append(qc)
            row = {"sample": name, "group": "", "quality": qc["quality"],
                   "peaks": qc["peaks"], "assigned": qc["assigned"],
                   "final": qc["final"], "assign_tol_ppm": qc["assign_tol_ppm"],
                   "error_rms_ppm": qc["error"]["rms_ppm"]}
            row.update(qc.get("metrics") or {})
            metrics_rows.append(row)
    finally:
        if db is not None:
            db.close()

    Q = pd.DataFrame(qcs)
    M = pd.DataFrame(metrics_rows)
    res: Dict[str, pd.DataFrame] = {"qc": Q, "metrics": M, "descriptors": M}
    if len(Q):
        Q.to_csv(out / "summary_qc.csv", index=False, encoding="utf-8-sig")
        M.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")
        # имя, которое читает web-выдача результатов (как у classic run_batch)
        M.to_csv(out / "summary_descriptors.csv", index=False, encoding="utf-8-sig")
    if formulas:
        allF = pd.concat(formulas, ignore_index=True)
        allF.to_csv(out / "all_formulas.csv", index=False, encoding="utf-8-sig")
        res["formulas"] = allF

    if collection and len(files) >= 2:
        specs = NomSpectrumList([
            NomSpectrum(table=pd.read_csv(out / "peaks" / f"{p.stem}.csv"))
            for p in files if (out / "peaks" / f"{p.stem}.csv").exists()
        ])
        for spec, p in zip(specs, [p for p in files if (out / "peaks" / f"{p.stem}.csv").exists()]):
            spec.metadata.add({"name": p.stem})
        try:
            if similarity_mode:
                sim = pd.DataFrame(specs.get_simmilarity(mode=similarity_mode),
                                   index=specs.get_names(), columns=specs.get_names())
                sim.to_csv(out / "similarity.csv", encoding="utf-8-sig")
                res["similarity"] = sim
            dens = specs.get_mol_density()
            dens.to_csv(out / "mol_density.csv", encoding="utf-8-sig")
            res["mol_density"] = dens
            sq = specs.get_square_vk()
            sq.to_csv(out / "vk_squares.csv", encoding="utf-8-sig")
            res["vk_squares"] = sq
        except Exception as exc:  # noqa: BLE001 — сводки не должны валить обработку
            (out / "collection_error.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
    return res
