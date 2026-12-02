"""Экспорт paper-артефактов: methods, таблицы S1–S3, checksums (этап 3.3)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .dataset import parse_formula, sample_summary


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _figures(features: pd.DataFrame, long: pd.DataFrame, out: Path) -> list:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    files = []

    comps = [parse_formula(f) for f in features.get("formula", pd.Series(dtype=str))]
    hc = [c.get("H", 0) / c["C"] for c in comps if c.get("C")]
    oc = [c.get("O", 0) / c["C"] for c in comps if c.get("C")]
    if len(hc) >= 2:
        inten = long.groupby("feature_id")["intensity"].mean()
        c = [float(inten.get(fid, 0.0)) for fid in features["feature_id"]]
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.scatter(oc, hc, c=np.log10(np.array(c) + 1.0), s=14, cmap="viridis")
        ax.set_xlabel("O/C"); ax.set_ylabel("H/C"); ax.set_title("van Krevelen")
        fig.tight_layout(); p = out / "figure_van_krevelen.png"; fig.savefig(p, dpi=180)
        plt.close(fig); files.append(p)

    t = long.dropna(subset=["err_ppm"]).sort_values("mz")
    if len(t) >= 2:
        w = max(5, len(t) // 20)
        roll = t["err_ppm"].rolling(window=w, center=True, min_periods=1).median()
        mad = t["err_ppm"].rolling(window=w, center=True, min_periods=1).apply(
            lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), raw=True)
        lo, hi = roll - 1.96 * mad, roll + 1.96 * mad
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.scatter(t["mz"], t["err_ppm"], s=8, alpha=0.6)
        ax.fill_between(t["mz"], lo, hi, alpha=0.2, color="C1", label="95% band")
        ax.plot(t["mz"], roll, lw=1.2, label="rolling median")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("m/z, Th"); ax.set_ylabel("error, ppm"); ax.legend()
        fig.tight_layout(); p = out / "figure_error.png"; fig.savefig(p, dpi=180)
        plt.close(fig); files.append(p)
    return files


def _methods(features: pd.DataFrame, long: pd.DataFrame, stats: pd.DataFrame,
             title: str, project: str, provenance: Optional[Dict]) -> str:
    n_samples = long["sample"].nunique() if len(long) else 0
    lines = [
        f"# {title or 'Dataset'}",
        "",
        f"Project: {project or '—'}.",
        "",
        "## Dataset assembly",
        "",
        f"Peaks were aligned across {n_samples} samples by m/z (0.5 ppm) and consolidated "
        f"to {len(features)} features. For each feature, one formula was selected by a "
        "confidence score (0.6·frequency + 0.3·mass-error + 0.1·intensity); alternative "
        "assignments are reported, including isobaric replacements N/CH2, S/O2 and O/NH2.",
        "",
        "Mass errors were checked against a rolling median by m/z; points beyond 4·MAD "
        "(floor 0.05 ppm) are flagged. Formulas present in the solvent blank were removed.",
        "",
    ]
    if provenance and provenance.get("steps"):
        lines += ["## Provenance", "", "| Stage | Algorithm | Version | Params hash |",
                  "|---|---|---|---|"]
        for s in provenance["steps"]:
            lines.append(f"| {s.get('stage')} | {s.get('algorithm')} | "
                         f"{s.get('version')} | `{(s.get('params_hash') or '')[:12]}` |")
        lines.append("")
    if stats is not None and len(stats):
        lines += ["## Statistics", "",
                  "Groups were compared with Mann–Whitney U, Cliff's delta and BH-adjusted p-values.",
                  ""]
    lines += ["## Files", "",
              "- `table_s1_features.csv` — aligned features and formulas;",
              "- `table_s2_samples.csv` — per-sample summary;",
              "- `table_s3_statistics.csv` — group comparison with bootstrap CI;",
              "- `figure_van_krevelen.png` — H/C vs O/C;",
              "- `figure_error.png` — mass error vs m/z.",
              ""]
    return "\n".join(lines)


def export_paper(out_dir: str, features: pd.DataFrame, long: pd.DataFrame,
                 stats: pd.DataFrame, title: str = "", project: str = "",
                 provenance: Optional[Dict] = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    s1_cols = [c for c in ("feature_id", "mz", "formula", "n_samples", "n_formulas",
                           "confidence", "formula_freq", "err_median", "alternatives",
                           "replacement_pairs", "in_blank") if c in features.columns]
    features[s1_cols].to_csv(out / "table_s1_features.csv", index=False)
    sample_summary(long).to_csv(out / "table_s2_samples.csv", index=False)
    if stats is not None and len(stats):
        stats.to_csv(out / "table_s3_statistics.csv", index=False)

    text = _methods(features, long, stats, title, project, provenance)
    (out / "paper_methods.md").write_text(text, encoding="utf-8")
    _figures(features, long, out)

    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "title": title, "project": project,
        "n_features": int(len(features)),
        "n_samples": int(long["sample"].nunique()) if len(long) else 0,
        "dataset_run_id": (provenance or {}).get("run_id"),
        "files": {p.name: _sha(p) for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return out
