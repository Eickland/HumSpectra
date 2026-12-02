"""Dataset-уровень: align, consolidate, error flags, blank, statistics, export (этап 3)."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .statistics import compare_groups


def load_result_tables(results_dir: str) -> Dict[str, pd.DataFrame]:
    """Прочитать formulas/*.csv (предпочтительно) или peaks/*.csv из папки run_batch."""
    root = Path(results_dir)
    for sub in ("formulas", "peaks"):
        d = root / sub
        if not d.is_dir():
            continue
        out = {}
        for f in sorted(d.glob("*.csv")):
            if f.stem.upper() != "BLANK":
                out[f.stem] = pd.read_csv(f)
        if out:
            return out
    raise ValueError(f"no formulas/peaks csv in {root}")


def _close(a: float, b: float, tol_ppm: float) -> bool:
    return abs(a - b) / b * 1e6 <= tol_ppm


def align_peaks(peaks_by_sample: Dict[str, pd.DataFrame], mz_tol_ppm: float = 0.5,
                rt_tol: Optional[float] = None,
                sample_ids: Optional[Dict[str, str]] = None,
                sample_meta: Optional[Dict[str, dict]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Сгруппировать пики разных проб по m/z (и RT) в features.

    Return: (features, long), где features — по строке на ион, long — по строке на
    «feature × sample».
    """
    rows = []
    for sample, df in peaks_by_sample.items():
        for _, r in df.iterrows():
            if not np.isfinite(r.get("mz_cal", np.nan)):
                continue
            formula = str(r.get("formula", "") or "")
            s34 = bool(r.get("S34_check")) if "S34_check" in r and pd.notna(r.get("S34_check")) else False
            iso = str(r.get("isotope", "") or "")
            rows.append(dict(sample=sample, mz=float(r["mz_cal"]),
                             sample_id=(sample_ids or {}).get(sample),
                             meta_json=json.dumps((sample_meta or {}).get(sample) or {},
                                                  ensure_ascii=False),
                             intensity=float(r.get("intensity", 0.0)),
                             err_ppm=float(r.get("err_ppm", np.nan)),
                             formula=formula, SN=float(r.get("SN", np.nan)),
                             S34_check=s34, isotope=iso,
                             rt=float(r["rt"]) if "rt" in r and pd.notna(r["rt"]) else None))
    if not rows:
        return (pd.DataFrame(columns=["feature_id", "mz", "n_samples", "n_formulas"]),
                pd.DataFrame(columns=["feature_id", "sample", "mz", "intensity", "err_ppm",
                                      "formula", "SN", "rt", "sample_id", "S34_check",
                                      "isotope", "meta_json"]))
    all_df = pd.DataFrame(rows).sort_values(["mz", "rt"], na_position="last").reset_index(drop=True)

    clusters, current = [], []
    ref = None
    for _, r in all_df.iterrows():
        same = False
        if current and ref is not None and _close(r["mz"], ref, mz_tol_ppm):
            same = True
            if rt_tol is not None and r["rt"] is not None and current[0]["rt"] is not None:
                same = abs(r["rt"] - current[0]["rt"]) <= rt_tol
        if same:
            current.append(r.to_dict())
            ref = float(np.median([x["mz"] for x in current]))
        else:
            if current:
                clusters.append(current)
            current = [r.to_dict()]
            ref = r["mz"]
    if current:
        clusters.append(current)

    feature_rows, long_rows = [], []
    for i, cl in enumerate(clusters, start=1):
        fid = f"F{i:06d}"
        best_by_sample = {}
        for r in cl:
            s = r["sample"]
            if s not in best_by_sample or r["intensity"] > best_by_sample[s]["intensity"]:
                best_by_sample[s] = r
        mz_med = float(np.median([r["mz"] for r in best_by_sample.values()]))
        for s, r in best_by_sample.items():
            long_rows.append(dict(feature_id=fid, sample=s, sample_id=r["sample_id"],
                                  meta_json=r["meta_json"],
                                  mz=r["mz"], intensity=r["intensity"], err_ppm=r["err_ppm"],
                                  formula=r["formula"], SN=r["SN"], rt=r["rt"],
                                  S34_check=r["S34_check"], isotope=r["isotope"]))
        feature_rows.append(dict(feature_id=fid, mz=mz_med,
                                 n_samples=len(best_by_sample)))
    features = pd.DataFrame(feature_rows)
    long = pd.DataFrame(long_rows)
    return features, long


_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_ELEM = {"C": 12.0, "H": 1.007825, "N": 14.003074, "O": 15.994915,
         "S": 31.972071, "P": 30.973762}


def parse_formula(formula: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for el, n in _FORMULA_RE.findall(formula or ""):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def formula_mass(comp: Dict[str, int]) -> float:
    return sum(_ELEM.get(el, 0.0) * n for el, n in comp.items())


def replacement_type(best: str, alt: str) -> str:
    """N/CH2, S/O2, O/NH2 — типовые изобарные замены при консолидации."""
    b, a = parse_formula(best), parse_formula(alt)
    d = {el: b.get(el, 0) - a.get(el, 0) for el in set(b) | set(a)}
    d = {el: v for el, v in d.items() if v}
    if d == {"N": 1, "C": -1, "H": -2}:
        return "N/CH2"
    if d == {"S": 1, "O": -2}:
        return "S/O2"
    if d == {"O": 1, "N": -1, "H": -2}:
        return "O/NH2"
    return ""


def consolidate(long: pd.DataFrame, error_tol_ppm: float = 0.5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Одна формула на feature: confidence = 0.6·частота + 0.3·|err| + 0.1·интенсивность."""
    cols = ["feature_id", "mz", "formula", "n_samples", "n_formulas", "alternatives",
            "confidence", "formula_freq", "err_median", "replacement_pairs",
            "isotope_support"]
    if not len(long):
        return pd.DataFrame(columns=cols), long
    long = long.copy()
    long["formula"] = long["formula"].fillna("")
    rows = []
    for fid, g in long.groupby("feature_id", sort=False):
        counts = Counter(g["formula"])
        n_samples = int(g["sample"].nunique())
        max_int = float(np.nanmax(g["intensity"])) if len(g) else 0.0
        cand = []
        for formula, count in counts.items():
            sub = g[g["formula"] == formula]
            err = float(np.nanmedian(np.abs(sub["err_ppm"]))) if len(sub) else np.inf
            inten = float(np.nanmean(sub["intensity"])) if len(sub) else 0.0
            freq = count / max(n_samples, 1)
            err_score = float(np.exp(-err / error_tol_ppm)) if np.isfinite(err) else 0.0
            int_score = inten / max_int if max_int > 0 else 0.0
            if "S34_check" in sub.columns:
                iso = (sub["S34_check"].fillna(False).astype(bool)
                       | sub.get("isotope", pd.Series("", index=sub.index)).isin(["13C", "34S"]))
                iso_support = float(iso.mean()) if len(sub) else 0.0
            else:
                iso_support = 0.0
            conf = (0.55 * freq + 0.25 * err_score + 0.10 * min(int_score, 1.0)
                    + 0.10 * iso_support)
            cand.append({"formula": formula, "count": count, "err": err,
                         "intensity": inten, "conf": conf, "freq": freq,
                         "iso": iso_support})
        cand.sort(key=lambda c: (-c["conf"], -c["count"], c["err"]))
        best = cand[0]
        reps = []
        for c in cand[1:]:
            typ = replacement_type(best["formula"], c["formula"])
            if typ:
                dm = (formula_mass(parse_formula(best["formula"]))
                      - formula_mass(parse_formula(c["formula"]))) * 1000.0
                reps.append(f"{c['formula']}->{best['formula']}:{typ}:{dm:+.1f}mDa")
        rows.append(dict(feature_id=fid, mz=float(g["mz"].median()),
                         formula=best["formula"], n_samples=n_samples,
                         n_formulas=len(cand),
                         alternatives=";".join(c["formula"] for c in cand[1:] if c["formula"]),
                         confidence=float(best["conf"]),
                         formula_freq=float(best["freq"]),
                         err_median=float(best["err"]) if np.isfinite(best["err"]) else None,
                         replacement_pairs=";".join(reps),
                         isotope_support=float(best["iso"])))
    features = pd.DataFrame(rows)
    keep = features[["feature_id", "formula", "confidence"]].rename(
        columns={"formula": "formula_final", "confidence": "feature_confidence"})
    long = long.merge(keep, on="feature_id", how="left")
    return features, long


def flag_errors(long: pd.DataFrame, window_frac: float = 0.05,
                n_sigma: float = 4.0) -> pd.Series:
    """Флаг статистически невероятного отклонения err_ppm от скользящего среднего."""
    if not len(long):
        return pd.Series(dtype=bool, index=long.index)
    t = long.sort_values("mz").copy()
    w = max(5, int(len(t) * window_frac))
    roll = t["err_ppm"].rolling(window=w, center=True, min_periods=1).median()
    r = t["err_ppm"] - roll
    mad = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
    mad = max(float(mad) if np.isfinite(mad) else 0.0, 0.05)  # floor 0.05 ppm
    flags = (np.abs(r) > n_sigma * mad)
    return flags.reindex(long.index).fillna(False).astype(bool)


def blank_filter(features: pd.DataFrame, blank_formulas) -> pd.DataFrame:
    out = features.copy()
    out["in_blank"] = out["formula"].isin(set(blank_formulas or ()))
    return out


def sample_summary(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, g in long.groupby("sample"):
        rows.append(dict(sample=sample, n_features=int(g["feature_id"].nunique()),
                         n_formulas=int(g["formula"].replace("", np.nan).nunique()),
                         intensity_sum=float(g["intensity"].sum())))
    return pd.DataFrame(rows)


def _boot_ci(x: pd.Series, n: int = 1000, seed: int = 0):
    v = np.asarray(pd.Series(x).dropna(), float)
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, size=(n, len(v)), replace=True), axis=1)
    return (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def dataset_statistics(long: pd.DataFrame, groups: Dict[str, str]) -> pd.DataFrame:
    """Сравнить группы по числу features/формул и суммарной интенсивности."""
    s = sample_summary(long)
    s["group"] = s["sample"].map(groups)
    s = s[s["group"].notna()]
    if s["group"].nunique() != 2:
        return pd.DataFrame()
    cols = ["n_features", "n_formulas", "intensity_sum"]
    out = compare_groups(s, "group", sorted(s["group"].unique()), cols)
    for g in sorted(s["group"].unique()):
        sub = s[s["group"] == g]
        for col in cols:
            lo, hi = _boot_ci(sub[col])
            mask = out["descriptor"] == col
            out.loc[mask, f"ci_low_{g}"] = lo
            out.loc[mask, f"ci_high_{g}"] = hi
    return out


def export_dataset(out_dir: str, features: pd.DataFrame, long: pd.DataFrame,
                   stats: pd.DataFrame, manifest: Optional[dict] = None,
                   deterministic: bool = False) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "dataset_features.csv", index=False)
    long.to_csv(out / "dataset_long.csv", index=False)
    if stats is not None and len(stats):
        stats.to_csv(out / "dataset_statistics.csv", index=False)
    meta = {"schema_version": "dataset_v1",
            "created": "dataset_v1" if deterministic else datetime.now().isoformat(timespec="seconds"),
            "n_features": int(len(features)), "n_rows": int(len(long)),
            "n_samples": int(long["sample"].nunique()) if len(long) else 0,
            **(manifest or {})}
    (out / "dataset_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    (out / "methods.md").write_text(methods_text(features, long), encoding="utf-8")
    return out


def methods_text(features: pd.DataFrame, long: pd.DataFrame) -> str:
    return (
        "# Dataset processing\n\n"
        f"Features aligned across {long['sample'].nunique() if len(long) else 0} samples; "
        f"{len(features)} ions, {long['feature_id'].nunique() if len(long) else 0} features. "
        "Formula consolidation: majority across samples, ties by median |m/z error| and intensity. "
        "Mass-error flags: rolling median, 4·MAD. Blank features removed by formula.\n"
    )


def run_dataset(results_dir: str, out_dir: str, groups: Optional[Dict[str, str]] = None,
                blank_formulas=None, sample_ids: Optional[Dict[str, str]] = None,
                sample_meta: Optional[Dict[str, dict]] = None) -> Dict[str, object]:
    """Собрать dataset-уровень из папки результатов run_batch (peaks/*.csv)."""
    import re
    root = Path(results_dir)
    peaks_by_sample = load_result_tables(results_dir)
    if not peaks_by_sample:
        raise ValueError(f"no result tables in {root}")

    if blank_formulas is None:
        bf = root / "blank_formulas.csv"
        blank_formulas = (set(pd.read_csv(bf)["formula"]) if bf.exists() else set())

    features, long = align_peaks(peaks_by_sample, mz_tol_ppm=0.5, sample_ids=sample_ids,
                                 sample_meta=sample_meta)
    features, long = consolidate(long)
    long["error_flag"] = flag_errors(long)
    features = blank_filter(features, blank_formulas)
    features = features[~features["in_blank"]].reset_index(drop=True)
    long = long[long["feature_id"].isin(features["feature_id"])].reset_index(drop=True)

    sample_groups = {}
    if groups:
        for sample in peaks_by_sample:
            for name, pattern in groups.items():
                if re.search(pattern, sample):
                    sample_groups[sample] = name
                    break
    stats = dataset_statistics(long, sample_groups) if sample_groups else pd.DataFrame()
    export_dataset(out_dir, features, long, stats,
                   manifest={"results_dir": str(root), "groups": sample_groups})
    return {"features": features, "long": long, "statistics": stats,
            "samples": sample_groups}
