"""Replay и сравнение run'ов по провенансу (этап 1.7, dataset — 3.4)."""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from .core.config import ResolvedConfig
from .core.registry import Registry
from .db.repository import ProvenanceDB
from .pipeline import run_spectrum


def _step_key(row: Dict[str, Any]) -> tuple:
    return row["stage"], row["algorithm"], row["params_hash"]


def compare_runs(db: ProvenanceDB, run_a: str, run_b: str,
                 ignore_steps: tuple = ()) -> Dict[str, Any]:
    """Сравнить два run по шагам и хэшам выходов."""
    a_run, b_run = db.run(run_a), db.run(run_b)
    a = {_step_key(r): r for r in db.steps(run_id=run_a) if r["stage"] not in ignore_steps}
    b = {_step_key(r): r for r in db.steps(run_id=run_b) if r["stage"] not in ignore_steps}
    common = sorted(set(a) & set(b))
    diff = []
    matched = 0
    for key in common:
        same = (a[key]["status"] == b[key]["status"] == "ok"
                and a[key]["output_hash"] == b[key]["output_hash"])
        if same:
            matched += 1
        else:
            diff.append({"stage": key[0], "algorithm": key[1],
                         "a": a[key]["output_hash"], "b": b[key]["output_hash"],
                         "status_a": a[key]["status"], "status_b": b[key]["status"]})
    return {
        "run_a": run_a, "run_b": run_b,
        "config_equal": a_run["config_hash"] == b_run["config_hash"],
        "n_steps_a": len(a), "n_steps_b": len(b), "n_common": len(common),
        "n_matched": matched, "n_diff": len(diff),
        "only_a": [{"stage": k[0], "algorithm": k[1]} for k in sorted(set(a) - set(b))],
        "only_b": [{"stage": k[0], "algorithm": k[1]} for k in sorted(set(b) - set(a))],
        "diffs": diff, "ignored": list(ignore_steps),
    }


def replay_run(db: ProvenanceDB, run_id: str, registry: Registry,
               new_run_id: Optional[str] = None) -> Dict[str, Any]:
    """Повторить run по сохранённому конфигу и источнику, сравнить хэши шагов."""
    run = db.run(run_id)
    spectra = db.spectra(run_id=run_id)
    if len(spectra) != 1:
        raise ValueError(f"replay expects exactly one spectrum per run, got {len(spectra)}")
    spec = spectra[0]
    source = spec["source_path"]
    if not source:
        raise ValueError(f"run {run_id}: spectrum has no source_path")
    config = ResolvedConfig.model_validate_json(run["config_json"])
    new_id = new_run_id or uuid.uuid4().hex
    if str(run["recipe"]).startswith("nomspectra"):
        # рецепты NOMspectra работают с таблицами пиков, а не с mzML-профилем
        from .nomspectra.run import run_nom_spectrum
        run_nom_spectrum(source, config, registry, db=db, name=spec["sample"] or None,
                         run_id=new_id)
    else:
        run_spectrum(source, config, registry, db=db, name=spec["sample"] or None,
                     run_id=new_id)
    report = compare_runs(db, run_id, new_id)
    report["new_run_id"] = new_id
    report["source"] = source
    return report


def replay_dataset_run(db: ProvenanceDB, run_id: str,
                       new_run_id: Optional[str] = None) -> Dict[str, Any]:
    """Повторить dataset-run (align/consolidate/flags/blank/stats) по его конфигу."""
    from .dataset_run import run_dataset_recorded
    run = db.run(run_id)
    cfg = json.loads(run["config_json"])
    results_dir = cfg.get("results_dir")
    if not results_dir:
        raise ValueError(f"run {run_id}: no results_dir in config")
    out_dir = cfg.get("out_dir") or tempfile.mkdtemp(prefix="hs_dataset_replay_")
    new_id = new_run_id or uuid.uuid4().hex
    run_dataset_recorded(results_dir, out_dir, groups=cfg.get("groups"), db=db,
                         run_id=new_id, project_id=run.get("project_id"),
                         experiment_id=run.get("experiment_id"))
    report = compare_runs(db, run_id, new_id)
    report.update(new_run_id=new_id, source=results_dir, kind="dataset")
    return report
