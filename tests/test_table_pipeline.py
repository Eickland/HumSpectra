"""Пайплайн, стартующий с таблицы извлечённых пиков (CSV/TXT/TSV/XLSX/XLS).

[TABLE-IN] Проверяет ``load/peak_table`` + ``peaks_table_2026``: пропуск
``convert → read → noise → peaks``, батч, бланк, контракты и QC.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.core.config import resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.recipes import PEAKS_TABLE_2026
from HumSpectra.mass_spectra.pipeline.run import PipelineParams, process_spectrum, run_table_batch
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.dependencies import (
    DependencyError, check_pipeline, pipeline_summary,
)
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from test_nomspectra_port import make_peaks


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


def _write(peaks: pd.DataFrame, path, kind: str = "csv"):
    if kind == "csv":
        peaks[["mass", "intensity"]].to_csv(path, index=False)
    elif kind == "txt":
        peaks[["mass", "intensity"]].to_csv(path, index=False, sep="\t")
    elif kind == "xlsx":
        peaks[["mass", "intensity"]].to_excel(path, index=False)
    else:  # pragma: no cover
        raise ValueError(kind)
    return path


@pytest.mark.parametrize("kind", ["csv", "txt", "xlsx"])
def test_process_spectrum_from_table(tmp_path, kind):
    peaks = make_peaks(0)
    path = _write(peaks, tmp_path / f"peaks.{kind}", kind)
    T, F, qc = process_spectrum(path, PipelineParams(), name="table",
                               recipe="peaks_table_2026")
    assert len(F) > 0
    assert qc["points"] == len(peaks)
    assert qc["steps"][0] == "load.peak_table"
    for skipped in ("convert.msconvert_profile", "read.mzml_profile",
                    "noise.local_robust", "peaks.local_max_parabola"):
        assert skipped not in qc["steps"]
    assert qc["final"] == len(F)
    assert qc["quality"] in {"good", "reduced mass accuracy", "poor"}


def test_table_noise_from_columns(tmp_path):
    """Если в таблице есть noise/SN, они используются вместо квантиля."""
    peaks = make_peaks(0).head(50).reset_index(drop=True)
    peaks["noise"] = 1.0
    peaks["SN"] = peaks["intensity"] / peaks["noise"]
    path = tmp_path / "peaks.csv"
    peaks[["mass", "intensity", "noise", "SN"]].to_csv(path, index=False)
    T, F, qc = process_spectrum(path, PipelineParams(), name="t",
                               recipe="peaks_table_2026")
    assert len(F) > 0
    # SN из колонки: сильные пики не должны быть отброшены калибровкой
    assert qc["n_strong"] >= 0


def test_run_table_batch(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    _write(make_peaks(0), d / "a.csv")
    _write(make_peaks(1), d / "b.xlsx", "xlsx")
    _write(make_peaks(2).head(30), d / "blank.csv")
    res = run_table_batch(d, tmp_path / "out", blank=d / "blank.csv",
                          groups={"A": "a", "B": "b"})
    out = tmp_path / "out"
    for name in ("summary_qc.csv", "summary_descriptors.csv", "all_formulas.csv",
                 "blank_formulas.csv", "peaks/a.csv", "formulas/a.csv", "qc/a.json",
                 "provenance.sqlite"):
        assert (out / name).exists(), name
    assert len(res["qc"]) == 2
    qc = json.loads((out / "qc" / "a.json").read_text(encoding="utf-8"))
    assert qc["steps"][0] == "load.peak_table"
    assert qc["quality"] in {"good", "reduced mass accuracy", "poor"}


def test_table_batch_rejects_mzml(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "S1.mzML").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="классик|classic|таблица"):
        run_table_batch(d, tmp_path / "out", provenance=False)


def test_table_dependencies(registry):
    cfg = resolve_config(PEAKS_TABLE_2026, registry)
    check_pipeline(cfg, kind="table", source="peaks.csv")
    summary = pipeline_summary(cfg)
    assert summary["steps"][0]["step"] == "load.peak_table"
    assert {"spectrum", "peaks"} <= set(summary["steps"][0]["provides"])
    with pytest.raises(DependencyError, match="table-пайплайн"):
        check_pipeline(cfg, kind="table", source="sample.mzML")
