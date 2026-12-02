"""Масс-разностная калибровка (calibrate.mass_diff, этап 2)."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..core.context import SpectrumContext
from ..core.data import CalibrationModel, StepResult
from ..core.hashing import hash_file
from .params import MassDiffParams

DIFFS: Dict[str, float] = {
    "CH2": 14.01565006,
    "O": 15.99491462,
    "H2": 2.01565006,
    "H2O": 18.01056468,
    "CO": 27.99491462,
    "CO2": 43.98982924,
    "CH2O": 30.01056468,
    "C2H4": 28.03130012,
    "O2": 31.98982924,
}

FRAGMENT_SETS: Dict[str, Dict[str, float]] = {
    "dom": dict(DIFFS),
    "dom_ns": {**DIFFS, "N": 14.00307400, "S": 31.97207100},
    "lignosulfonate": {
        "CH2": 14.01565006, "O": 15.99491462, "H2": 2.01565006,
        "H2O": 18.01056468, "SO3": 79.95681500, "CO2": 43.98982924,
        "CH2O": 30.01056468, "O2": 31.98982924,
    },
    "custom": {},
}


def load_fragment_file(path: str) -> Dict[str, float]:
    """CSV (name,mass), JSON (dict или list of {name,mass}), YAML при наличии PyYAML."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"fragments file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif suffix == ".csv":
        rows = list(csv.reader(p.read_text(encoding="utf-8").splitlines()))
        if not rows:
            raise ValueError(f"{p}: empty CSV")
        header = [x.strip().lower() for x in rows[0]]
        if "name" in header and "mass" in header:
            i_name, i_mass = header.index("name"), header.index("mass")
            body = rows[1:]
        else:
            i_name, i_mass, body = 0, 1, rows
        data = {}
        for row in body:
            if len(row) < 2 or not row[i_name].strip():
                continue
            try:
                data[row[i_name].strip()] = float(row[i_mass])
            except ValueError:
                continue  # header без name/mass
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as e:
            raise ValueError("YAML requires PyYAML: pip install pyyaml") from e
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"{p}: unsupported fragments format (json/csv/yaml)")

    if isinstance(data, list):
        data = {str(x["name"]): float(x["mass"]) for x in data}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected mapping name -> mass")
    out = {}
    for k, v in data.items():
        name = str(k).strip()
        try:
            mass = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{p}: bad mass for {name!r}")
        out[name] = mass
    return out


def resolve_fragments(p: MassDiffParams) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    """Имена, массы и метаданные (путь/хэш) для выбранного набора."""
    meta: Dict[str, str] = {}
    if p.fragment_set == "custom":
        diffs = dict(p.custom_diffs)
    elif p.fragment_set == "file":
        assert p.fragments_file is not None
        diffs = load_fragment_file(p.fragments_file)
        meta = {"fragments_file": str(Path(p.fragments_file)),
                "fragments_sha256": hash_file(p.fragments_file)}
    else:
        diffs = dict(FRAGMENT_SETS[p.fragment_set])
    if len(diffs) < 2:
        raise ValueError("fragment set must contain at least 2 fragments")
    names = np.array(list(diffs.keys()))
    masses = np.array(list(diffs.values()), dtype=float)
    if np.any(masses <= 0):
        raise ValueError("fragment masses must be positive")
    order = np.argsort(masses)
    if np.any(np.diff(masses[order]) < 0.001):
        raise ValueError("fragment masses must differ by at least 1 mDa")
    return names, masses, meta


def _pairs(mz: np.ndarray, sn: np.ndarray, p: MassDiffParams,
           names: np.ndarray, masses: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.where(sn >= p.strong_sn)[0]
    if len(idx) < 10:
        return np.array([]), np.array([]), np.array([], dtype=object)
    idx = idx[np.argsort(mz[idx])]
    m = mz[idx]
    xs, es, labs = [], [], []
    for a in range(len(m)):
        hi = min(np.searchsorted(m, m[a] + p.max_delta_da, side="right"),
                 a + 1 + p.max_neighbors)
        if hi <= a + 1:
            continue
        d = m[a + 1:hi] - m[a]
        mid = m[a] + d / 2.0
        tol = np.maximum(p.tol_mda * 1e-3, p.tol_rel * mid)
        diff = np.abs(d[:, None] - masses[None, :])
        k = diff.argmin(axis=1)
        e = d - masses[k]
        second = np.partition(diff, 1, axis=1)[:, 1]
        ok = (np.abs(e) <= tol) & (second > tol)
        if not ok.any():
            continue
        xs.append(mid[ok])
        es.append((d[ok] / masses[k[ok]] - 1.0) * 1e6)
        labs.append(names[k[ok]])
    if not xs:
        return np.array([]), np.array([]), np.array([], dtype=object)
    return np.concatenate(xs), np.concatenate(es), np.concatenate(labs)


def _bins(mid: np.ndarray, e: np.ndarray, lab: np.ndarray, p: MassDiffParams) -> pd.DataFrame:
    if not len(mid):
        return pd.DataFrame(columns=["mz", "e", "mad", "n"])
    b = np.floor(mid / p.bin_width_da).astype(int)
    rows = []
    for bv in np.unique(b):
        sel = b == bv
        labels = lab[sel]
        counts = Counter(labels)
        keep = np.array([counts[x] >= p.min_recurrence for x in labels])
        ev = e[sel][keep]
        if len(ev) < p.min_bin_pairs:
            continue
        med = float(np.median(ev))
        mad = float(1.4826 * np.median(np.abs(ev - med)))
        rows.append((float(np.median(mid[sel])), med, mad, int(len(ev))))
    return pd.DataFrame(rows, columns=["mz", "e", "mad", "n"])


def _design(mz: np.ndarray, p: MassDiffParams) -> np.ndarray:
    u = (np.asarray(mz, float) - 400.0) / 100.0
    if p.fit == "quadratic":
        return np.c_[np.ones_like(u), u, u * u]
    return np.c_[np.ones_like(u), u]


def _eval(beta: np.ndarray, mz: np.ndarray, p: MassDiffParams) -> np.ndarray:
    u = (np.asarray(mz, float) - 400.0) / 100.0
    if p.fit == "quadratic":
        return beta[0] + beta[1] * u + beta[2] * u * u
    return beta[0] + beta[1] * u


def _fit(bins: pd.DataFrame, p: MassDiffParams):
    mz = bins["mz"].to_numpy(float)
    y = bins["e"].to_numpy(float)
    w = np.sqrt(bins["n"].to_numpy(float))
    A = _design(mz, p)
    beta = np.zeros(A.shape[1])
    for _ in range(12):
        beta, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        r = y - A @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        hw = 1.0 / np.sqrt(1.0 + (r / (1.5 * s)) ** 2)
        w = np.sqrt(bins["n"].to_numpy(float)) * hw
    r = y - _eval(beta, mz, p)
    rms = float(np.sqrt(np.average(r ** 2, weights=bins["n"].to_numpy(float))))
    return beta, rms


def calibrate_mass_diff(peaks: pd.DataFrame, p: MassDiffParams):
    """Вернуть (predict, report). При нехватке пар — нулевая модель и fallback=True."""
    mz = peaks["mz"].to_numpy(float)
    sn = peaks["SN"].to_numpy(float)
    names, masses, meta = resolve_fragments(p)
    mid, e, lab = _pairs(mz, sn, p, names, masses)
    bins = _bins(mid, e, lab, p)
    if len(mid) < p.min_pairs or len(bins) < 3:
        return (lambda m: np.zeros_like(np.asarray(m, float)),
                {"fallback": True, "n_pairs": int(len(mid)), "n_bins": int(len(bins)),
                 "rms": None, "a": 0.0, "b": 0.0, "c": 0.0,
                 "fragment_set": p.fragment_set, "n_fragments": int(len(masses)), **meta})
    beta, rms = _fit(bins, p)
    # e_obs(mid) = e(mid) + (m/100)·de/dm; для линейной модели e_obs = (a+4b) + 2b·u.
    if p.fit == "linear":
        b = float(beta[1]) / 2.0
        a = float(beta[0]) - 4.0 * b
        eff = np.array([a, b])
    else:
        c = float(beta[2]) / 3.0
        b = (float(beta[1]) - 8.0 * c) / 2.0
        a = float(beta[0]) - 4.0 * b
        eff = np.array([a, b, c])
    report = {"fallback": False, "n_pairs": int(len(mid)), "n_bins": int(len(bins)),
              "rms": rms, "a": float(eff[0]), "b": float(eff[1]),
              "c": float(eff[2]) if len(eff) > 2 else 0.0,
              "rms_obs": rms, "fit": p.fit, "strong_sn": p.strong_sn,
              "fragment_set": p.fragment_set, "n_fragments": int(len(masses)), **meta}
    return (lambda m, e=eff: _eval(e, m, p)), report


class MassDiffRunner:
    def run(self, ctx: SpectrumContext, params: MassDiffParams) -> StepResult:
        peaks = ctx.require("peaks")
        model, report = calibrate_mass_diff(peaks, params)
        mp = {"algorithm": "mass_diff", **params.model_dump(mode="json"),
              "a": report["a"], "b": report["b"], "c": report["c"]}
        for key in ("fragments_file", "fragments_sha256"):
            if key in report:
                mp[key] = report[key]
        cm = CalibrationModel(kind="mass_diff", params=mp, predict=model,
                              report=report)
        ctx.calibration = cm
        peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
        peaks["mz_cal"] = peaks["mz"] / (1.0 + peaks["calib_ppm"] * 1e-6)
        return StepResult(output=cm, metrics={
            "n_pairs": report["n_pairs"], "n_bins": report["n_bins"],
            "rms": report["rms"], "a": report["a"], "b": report["b"],
            "fallback": report["fallback"]})
