"""Контракты артефактов пайплайна FT-ICR MS (Phase 0).

Фиксируют имена/типы колонок для peaks/formulas и обязательные ключи qc.
Версия контракта пишется в artifact и проверяется при чтении/записи.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

CONTRACTS_VERSION = "2"

PEAKS_COLUMNS: tuple[str, ...] = (
    "sample", "mz_raw", "mz_cal", "calib_ppm", "intensity", "noise", "SN", "apex",
    "C", "H", "O", "N", "S", "theo_mz", "err_ppm", "assigned", "charge", "n_candidates",
    "formula", "isotope", "parent", "S34_check", "duplicate_formula", "contaminant",
    "polyether_series", "in_blank", "passes_filters", "final",
)

FORMULAS_COLUMNS: tuple[str, ...] = (
    "formula", "charge", "C", "H", "O", "N", "S", "theo_mz", "mz_cal", "err_ppm",
    "n_candidates", "intensity", "rel_intensity", "SN", "S34_check", "elemental_class",
    "H/C", "O/C", "DBE", "DBE-O", "DBE-OC", "AI", "AI_mod", "NOSC", "CRAM",
    "class_laszakovits", "square",
)

QC_REQUIRED_KEYS: tuple[str, ...] = (
    "sample", "file", "scans", "points", "peaks", "assigned", "final", "quality",
    "assign_tol_ppm", "params", "descriptors",
)

QC_QUALITY_VALUES = {"good", "reduced mass accuracy", "poor", "blank"}


def _check_columns(df: pd.DataFrame, required: Sequence[str], kind: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{kind}: missing columns {missing}")
    if df.columns.duplicated().any():
        raise ValueError(f"{kind}: duplicate columns {df.columns[df.columns.duplicated()].tolist()}")


def validate_peaks(df: pd.DataFrame, require_sample: bool = False) -> pd.DataFrame:
    """Проверить контракт peaks. Возвращает df (для цепочек).

    ``sample`` добавляется на уровне batch (run_batch), поэтому для одного
    спектра (process_spectrum) он не обязателен.
    """
    required = PEAKS_COLUMNS if require_sample else tuple(c for c in PEAKS_COLUMNS if c != "sample")
    _check_columns(df, required, "peaks")
    for col in ("mz_raw", "intensity", "noise", "SN", "C", "H", "O", "N", "S", "charge"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"peaks: column {col} must be numeric")
    if df["mz_raw"].isna().any():
        raise ValueError("peaks: mz_raw must not be null")
    if (df["intensity"] < 0).any():
        raise ValueError("peaks: intensity must be >= 0")
    _validate_charge(df, "peaks", assigned_col="assigned", allow_zero=True)
    return df


def validate_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Проверить контракт formulas."""
    _check_columns(df, FORMULAS_COLUMNS, "formulas")
    if df.duplicated(["formula", "charge"]).any():
        raise ValueError("formulas: (formula, charge) must be unique")
    if df["formula"].isna().any() or (df["formula"].astype(str).str.len() == 0).any():
        raise ValueError("formulas: formula must not be empty")
    for col in ("C", "H", "O", "N", "S", "theo_mz", "mz_cal", "err_ppm", "intensity", "charge"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"formulas: column {col} must be numeric")
    _validate_charge(df, "formulas", assigned_col=None, allow_zero=False)
    return df


def _validate_charge(df: pd.DataFrame, kind: str, assigned_col: str | None,
                     allow_zero: bool) -> None:
    """``charge`` — целое: 0 у неприписанных пиков, ≥1 у приписанных/формул."""
    charge = df["charge"]
    if charge.isna().any():
        raise ValueError(f"{kind}: charge must not be null")
    values = charge.to_numpy(dtype=float)
    if not np.allclose(values, np.round(values)):
        raise ValueError(f"{kind}: charge must be integer")
    if allow_zero:
        if (values < 0).any():
            raise ValueError(f"{kind}: charge must be >= 0")
        if assigned_col is not None and assigned_col in df.columns:
            assigned = df[assigned_col].fillna(False).astype(bool).to_numpy()
            if (assigned & (values < 1)).any():
                raise ValueError(f"{kind}: assigned peaks must have charge >= 1")
            if (~assigned & (values != 0)).any():
                raise ValueError(f"{kind}: unassigned peaks must have charge = 0")
    elif (values < 1).any():
        raise ValueError(f"{kind}: formula charge must be >= 1")


def validate_qc(obj: Mapping[str, object]) -> Mapping[str, object]:
    """Проверить обязательные ключи qc и допустимые значения quality."""
    missing = [k for k in QC_REQUIRED_KEYS if k not in obj]
    if missing:
        raise ValueError(f"qc: missing keys {missing}")
    if obj["quality"] not in QC_QUALITY_VALUES:
        raise ValueError(f"qc: unexpected quality {obj['quality']!r}")
    if not isinstance(obj["params"], dict):
        raise ValueError("qc: params must be a dict")
    if not isinstance(obj["descriptors"], dict):
        raise ValueError("qc: descriptors must be a dict")
    return obj


def contract_schema() -> Dict[str, object]:
    """JSON-совместимое описание контракта для manifest/DB."""
    return {
        "version": CONTRACTS_VERSION,
        "peaks": list(PEAKS_COLUMNS),
        "formulas": list(FORMULAS_COLUMNS),
        "qc_required": list(QC_REQUIRED_KEYS),
        "qc_quality": sorted(QC_QUALITY_VALUES),
    }
