"""Чтение TIC/NS из Bruker analysis.baf (Apex) — этап 3.7."""
from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .apex_method import read_apex_method


@contextmanager
def _baf(d_path: str):
    try:
        from pyBaf2Sql import BafData
        from pyBaf2Sql.init_baf2sql import init_baf2sql_api
    except ImportError as e:
        raise RuntimeError("pyBaf2Sql is required for BAF reading") from e
    p = Path(d_path)
    if not p.is_dir():
        raise FileNotFoundError(p)
    api = init_baf2sql_api()
    tmp = None
    bd = None
    try:
        if os.access(p, os.W_OK):
            try:
                bd = BafData(str(p), api)
            except Exception:
                bd = None
        if bd is None:
            tmp = tempfile.mkdtemp(prefix="hs_baf_")
            dst = Path(tmp) / p.name
            dst.mkdir()
            for f in p.glob("analysis.baf*"):
                shutil.copy2(f, dst / f.name)
            bd = BafData(str(dst), api)
        yield bd
    finally:
        try:
            bd.close_sql_connection()
        except Exception:
            pass
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def read_baf_summary(d_path: str) -> pd.DataFrame:
    """Таблица спектров BAF: spectrum_id, rt, tic, max_intensity."""
    with _baf(d_path) as bd:
        s = bd.analysis.get("Spectra")
        if s is None or not len(s):
            raise ValueError(f"{d_path}: no Spectra table in BAF")
        return pd.DataFrame({
            "spectrum_id": s["Id"].astype(int),
            "rt": pd.to_numeric(s.get("Rt"), errors="coerce"),
            "tic": pd.to_numeric(s.get("SumIntensity"), errors="coerce"),
            "max_intensity": pd.to_numeric(s.get("MaxIntensity"), errors="coerce"),
        })


def baf_tic_per_scan(d_path: str) -> float:
    """TIC/NS: TIC одного спектра, нормированный на число накоплений NS."""
    s = read_baf_summary(d_path)
    v = s["tic"].dropna()
    if not len(v):
        raise ValueError(f"{d_path}: no TIC values")
    tic = float(v.median())
    ns = read_apex_method(d_path).get("NS")
    return tic / float(ns) if ns else tic


def baf_load(d_path: str) -> Dict[str, object]:
    """TIC, NS и TIC/NS для load-модели."""
    s = read_baf_summary(d_path)
    v = s["tic"].dropna()
    tic = float(v.median()) if len(v) else None
    m = read_apex_method(d_path)
    ns = m.get("NS")
    return {"tic": tic, "ns": ns, "ns_status": m.get("NS_status"),
            "tic_per_scan": (tic / float(ns)) if (tic is not None and ns) else tic}


def baf_metadata(d_path: str) -> Dict[str, Optional[str]]:
    """Ключевые свойства BAF (sample name, method, datetime)."""
    with _baf(d_path) as bd:
        props = bd.analysis.get("Properties", {}) or {}
        return {k: props.get(k) for k in (
            "SampleName", "AcquisitionMethod", "AcquisitionDateTime",
            "InstrumentName", "AcquisitionSoftware")}
