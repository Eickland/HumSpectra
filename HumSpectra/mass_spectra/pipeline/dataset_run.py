"""Dataset-конвейер с записью провенанса (этап 3)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .core.hashing import hash_file, hash_frame, hash_json
from .core.provenance import ArtifactRecord, Recorder
from .dataset import (
    align_peaks, blank_filter, consolidate, dataset_statistics, export_dataset, flag_errors,
    load_result_tables,
)


def _load_peaks(results_dir: str) -> Dict[str, pd.DataFrame]:
    return load_result_tables(results_dir)


def run_dataset_recorded(results_dir: str, out_dir: str,
                         groups: Optional[Dict[str, str]] = None,
                         db=None, run_id: Optional[str] = None,
                         project_id: Optional[str] = None,
                         experiment_id: Optional[str] = None,
                         sample_ids: Optional[Dict[str, str]] = None,
                         sample_meta: Optional[Dict[str, dict]] = None) -> Dict[str, object]:
    """align → consolidate → flags → blank → statistics → export, с dataset-step'ами."""
    import re
    peaks_by_sample = _load_peaks(results_dir)
    cfg = {"results_dir": str(results_dir), "out_dir": str(out_dir),
           "groups": groups or {}}
    rec = Recorder()
    run_id = run_id or uuid.uuid4().hex
    rec.begin_run(run_id, "dataset_v1", cfg, hash_json(cfg),
                  project_id=project_id, experiment_id=experiment_id)
    input_hash = hash_json({s: hash_frame(df) for s, df in peaks_by_sample.items()})
    if sample_ids is None and db is not None and project_id:
        by_code = {r["code"]: r["sample_id"] for r in db.samples(project_id)}
        sample_ids = {s: by_code[s] for s in peaks_by_sample if s in by_code}
    if sample_meta is None and db is not None and project_id:
        meta_by_code = {}
        for r in db.samples(project_id):
            try:
                meta_by_code[r["code"]] = json.loads(r.get("meta_json") or "{}")
            except (TypeError, ValueError):
                meta_by_code[r["code"]] = {}
        sample_meta = {s: meta_by_code[s] for s in peaks_by_sample if s in meta_by_code}

    features, long = align_peaks(peaks_by_sample, mz_tol_ppm=0.5, sample_ids=sample_ids,
                                 sample_meta=sample_meta)
    out_hash = hash_json({"features": hash_frame(features), "long": hash_frame(long)})
    rec.add_step("align", "mz_tol_cluster", "1.0.0", {"mz_tol_ppm": 0.5},
                 scope="dataset", input_hash=input_hash, output_hash=out_hash,
                 metrics={"features": int(len(features)), "rows": int(len(long))})
    prev = out_hash

    features, long = consolidate(long)
    out_hash = hash_json({"features": hash_frame(features), "long": hash_frame(long)})
    rec.add_step("consolidate", "majority_consensus", "1.0.0", {},
                 scope="dataset", input_hash=prev, output_hash=out_hash,
                 metrics={"features": int(len(features)),
                          "multi_formula": int((features["n_formulas"] > 1).sum())})
    prev = out_hash

    long["error_flag"] = flag_errors(long)
    out_hash = hash_frame(long)
    rec.add_step("error_flags", "rolling_mad", "1.0.0", {"n_sigma": 4.0},
                 scope="dataset", input_hash=prev, output_hash=out_hash,
                 metrics={"flagged": int(long["error_flag"].sum())})
    prev = out_hash

    bf = Path(results_dir) / "blank_formulas.csv"
    blank = set(pd.read_csv(bf)["formula"]) if bf.exists() else set()
    features_flagged = blank_filter(features, blank)
    n_blank = int(features_flagged["in_blank"].sum())
    features = features_flagged[~features_flagged["in_blank"]].reset_index(drop=True)
    long = long[long["feature_id"].isin(features["feature_id"])].reset_index(drop=True)
    out_hash = hash_frame(features)
    rec.add_step("blank", "formula_subtract", "1.0.0", {},
                 scope="dataset", input_hash=prev, output_hash=out_hash,
                 metrics={"in_blank": n_blank, "features": int(len(features))})
    prev = out_hash

    sample_groups = {}
    if groups:
        for sample in peaks_by_sample:
            for name, pattern in groups.items():
                if re.search(pattern, sample):
                    sample_groups[sample] = name
                    break
    stats = dataset_statistics(long, sample_groups) if sample_groups else pd.DataFrame()
    if len(stats):
        out_hash = hash_frame(stats)
        rec.add_step("statistics", "mann_whitney_cliff_bh", "1.0.0",
                     {"group_by": "sample"}, scope="dataset", input_hash=prev,
                     output_hash=out_hash, metrics={"rows": int(len(stats))})
        prev = out_hash

    out = export_dataset(out_dir, features, long, stats,
                         manifest={"results_dir": str(results_dir), "groups": sample_groups},
                         deterministic=True)
    artifacts = []
    for f in ("dataset_features.csv", "dataset_long.csv", "dataset_statistics.csv",
              "dataset_manifest.json", "methods.md"):
        p = Path(out) / f
        if p.exists():
            artifacts.append(ArtifactRecord(kind="dataset", path=str(p),
                                            sha256=hash_file(p),
                                            schema_version="dataset_v1"))
    rec.add_step("export", "files", "1.0.0", {}, scope="dataset",
                 input_hash=prev, output_hash=hash_json([a.sha256 for a in artifacts]),
                 metrics={"files": len(artifacts)}, artifacts=artifacts)

    if db is not None:
        rec.flush(db)
        db.finish_run(run_id, "ok")
    return {"features": features, "long": long, "statistics": stats,
            "samples": sample_groups, "run_id": run_id,
            "provenance": rec.provenance_block()}
