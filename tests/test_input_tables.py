"""Табличные входы платформы: CSV/TXT/TSV/XLSX/XLS.

[NOM-EXT] Проверяют ``pipeline.tables`` (чтение, автоопределение разделителя и
колонок), ``NomSpectrum.read_table``, ``find_inputs(include_tables=True)`` и
сквозной NOM-pipeline из xlsx/tsv.
"""
from __future__ import annotations

import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.convert import find_inputs
from HumSpectra.mass_spectra.pipeline.core.config import resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.nomspectra.run import run_nom_spectrum
from HumSpectra.mass_spectra.pipeline.nomspectra.spectrum import NomSpectrum
from HumSpectra.mass_spectra.pipeline.recipes import NOMSPECTRA_2026
from HumSpectra.mass_spectra.pipeline.stages import load_catalog, load_nom_catalog
from HumSpectra.mass_spectra.pipeline.stages.nom_runners import load_nom_runners
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from HumSpectra.mass_spectra.pipeline.tables import (
    TABLE_SUFFIXES, ensure_mass_intensity, is_table, read_peak_table,
)
from test_nomspectra_port import make_peaks


def _raw() -> pd.DataFrame:
    """Колонки не по-платформенному: m/z и I (как из прибора/чужого софта)."""
    return pd.DataFrame({"m/z": [202.2, 200.05, 201.1], "I": [30.0, 10.0, 20.0]})


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    load_nom_catalog(reg)
    load_nom_runners(reg)
    return reg


def test_suffixes_and_is_table():
    for suffix in TABLE_SUFFIXES:
        assert is_table("x" + suffix)
    assert not is_table("x.mzML") and not is_table("x.d")


@pytest.mark.parametrize("kind", ["csv", "txt", "tsv", "xlsx"])
def test_read_peak_table_formats(tmp_path, kind):
    """Разделители и Excel читаются одинаково; m/z/I → mass/intensity."""
    path = tmp_path / f"peaks.{kind}"
    df = _raw()
    if kind == "csv":
        df.to_csv(path, index=False)
    elif kind in ("txt", "tsv"):
        df.to_csv(path, index=False, sep="\t")
    else:
        df.to_excel(path, index=False)

    out = read_peak_table(path)
    assert list(out.columns) == ["mass", "intensity"]
    assert len(out) == 3
    assert out["mass"].tolist() == pytest.approx([202.2, 200.05, 201.1])


def test_read_peak_table_explicit_sep_and_sheet(tmp_path):
    df = _raw()
    semicolon = tmp_path / "s.csv"
    df.to_csv(semicolon, index=False, sep=";")
    pd.testing.assert_frame_equal(read_peak_table(semicolon, sep=";"),
                                  read_peak_table(semicolon), check_dtype=False)

    book = tmp_path / "book.xlsx"
    with pd.ExcelWriter(book) as writer:
        df.to_excel(writer, sheet_name="first", index=False)
        df.iloc[:1].to_excel(writer, sheet_name="second", index=False)
    assert len(read_peak_table(book, sheet=0)) == 3
    assert len(read_peak_table(book, sheet="second")) == 1


def test_missing_columns_message(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="mapper"):
        ensure_mass_intensity(read_peak_table(path), path)


def test_nom_read_table_matches_read_csv(tmp_path):
    """read_table (csv, авто) даёт ту же таблицу, что read_csv (точный порт)."""
    df = pd.DataFrame({"mass": [201.1, 200.05, 202.2], "intensity": [10.0, 20.0, 30.0]})
    path = tmp_path / "p.csv"
    df.to_csv(path, index=False)
    a = NomSpectrum.read_csv(path, take_only_mz=True)
    b = NomSpectrum.read_table(path, take_only_mz=True)
    pd.testing.assert_frame_equal(a.table, b.table, check_dtype=False)
    assert dict(a.metadata) == dict(b.metadata)

    filtered = NomSpectrum.read_table(path, mass_min=200.1, take_only_mz=True)
    assert filtered.table["mass"].min() > 200.1


def test_find_inputs_tables(tmp_path):
    (tmp_path / "day1").mkdir()
    (tmp_path / "day1" / "A.mzML").write_text("x", encoding="utf-8")
    pd.DataFrame({"mass": [1.0], "intensity": [1.0]}).to_csv(tmp_path / "day1" / "B.csv", index=False)
    (tmp_path / "day1" / "C.txt").write_text("mass\tintensity\n1\t1\n", encoding="utf-8")
    (tmp_path / "day1" / "D.xlsx").write_bytes(b"x")  # фикстура: важно расширение, не содержимое

    plain = {p.name for p in find_inputs(tmp_path)}
    assert plain == {"A.mzML"}
    with_tables = {p.name for p in find_inputs(tmp_path, include_tables=True)}
    assert with_tables == {"A.mzML", "B.csv", "C.txt", "D.xlsx"}


def test_run_nom_pipeline_from_xlsx(registry, tmp_path):
    """Сквозной NOM-рецепт принимает xlsx без конвертации в CSV."""
    peaks = make_peaks(0)
    path = tmp_path / "sample.xlsx"
    peaks[["mass", "intensity"]].to_excel(path, index=False)
    cfg = resolve_config(NOMSPECTRA_2026, registry)
    T, F, qc = run_nom_spectrum(path, cfg, registry, name="xlsx",
                                export_dir=tmp_path / "out")
    assert qc["points"] == len(peaks)
    assert qc["assigned"] > 0
    assert len(qc["provenance"]["steps"]) == len(cfg.steps)
    assert (tmp_path / "out" / "peaks" / "xlsx.csv").exists()


def test_run_nom_pipeline_from_tsv(registry, tmp_path):
    peaks = make_peaks(1)
    path = tmp_path / "sample.txt"
    peaks[["mass", "intensity"]].to_csv(path, index=False, sep="\t")
    cfg = resolve_config(NOMSPECTRA_2026, registry)
    T, F, qc = run_nom_spectrum(path, cfg, registry, name="txt")
    assert qc["points"] == len(peaks)
    assert qc["assigned"] > 0


def test_run_batch_rejects_table_input(tmp_path):
    """Классический run_batch не молчит на CSV, а подсказывает nom-путь."""
    from HumSpectra.mass_spectra.pipeline.run import run_batch

    path = tmp_path / "peaks.csv"
    pd.DataFrame({"mass": [200.0], "intensity": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="run_nom"):
        run_batch([path], tmp_path / "out", provenance=False)
