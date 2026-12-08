"""Нативный TMDS: нейтральные массы, (formula, charge), C13, max_anchors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.assignment import mark_duplicates
from HumSpectra.mass_spectra.pipeline.contracts import (
    FORMULAS_COLUMNS, PEAKS_COLUMNS, validate_formulas,
)
from HumSpectra.mass_spectra.pipeline.library import C13_DELTA, formula_library, ion_shift
from HumSpectra.mass_spectra.pipeline.core.config import resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.recipes import PEAKS_TABLE_TMDS_2026
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.dependencies import check_pipeline
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from HumSpectra.mass_spectra.pipeline.run import PipelineParams, process_spectrum
from HumSpectra.mass_spectra.pipeline.stages.params import TmdsParams
from HumSpectra.mass_spectra.pipeline.tmds import enrich_by_tmds
from test_nomspectra_port import make_peaks


def _lib_row(c, h, o=5, n=0, s=0):
    lib = formula_library()
    row = lib[(lib.C == c) & (lib.H == h) & (lib.O == o) & (lib.N == n) & (lib.S == s)]
    assert len(row) == 1, (c, h, o)
    return row.iloc[0]


def _row(c, h, z=1, assigned=True, mass=None, intensity=1000.0):
    f = _lib_row(c, h)
    shift = ion_shift("-")
    return {
        "mz_cal": (mass if mass is not None else f["mass"]) / z - shift,
        "intensity": intensity, "assigned": assigned, "charge": z if assigned else 0,
        "formula": f"C{c}H{h}O5" if assigned else "",
        "C": c if assigned else 0, "H": h if assigned else 0,
        "O": 5 if assigned else 0, "N": 0, "S": 0,
        "theo_mz": f["mass"] / z - shift if assigned else np.nan,
        "err_ppm": 0.0 if assigned else np.nan,
        "n_candidates": 1 if assigned else 0,
    }


def _table(anchors, target=None, satellites=True, target_z=1):
    rows = []
    for c, h in anchors:
        rows.append(_row(c, h))
        if satellites:
            f = _lib_row(c, h)
            rows.append(_row(c, h, assigned=False, mass=f["mass"] + C13_DELTA,
                             intensity=100.0))
    if target is not None:
        rows.append(_row(*target, z=target_z, assigned=False, intensity=800.0))
    return pd.DataFrame(rows)


def test_N_formula_charge_unique():
    f = pd.DataFrame([{**{"formula": "C10H16O5", "charge": 1, "C": 10, "H": 16, "O": 5,
                          "N": 0, "S": 0, "theo_mz": 1.0, "mz_cal": 1.0, "err_ppm": 0.0,
                          "n_candidates": 1, "intensity": 1.0, "rel_intensity": 1.0,
                          "SN": 1.0, "S34_check": "", "elemental_class": "CHO",
                          "H/C": 1.6, "O/C": 0.5, "DBE": 3.0, "DBE-O": -2.0,
                          "DBE-OC": -0.2, "AI": 0.0, "AI_mod": 0.0, "NOSC": 0.5,
                          "CRAM": False, "class_laszakovits": "x", "square": "D01"}},
                         {**{"formula": "C10H16O5", "charge": 2, "C": 10, "H": 16, "O": 5,
                             "N": 0, "S": 0, "theo_mz": 0.5, "mz_cal": 0.5, "err_ppm": 0.0,
                             "n_candidates": 1, "intensity": 1.0, "rel_intensity": 1.0,
                             "SN": 1.0, "S34_check": "", "elemental_class": "CHO",
                             "H/C": 1.6, "O/C": 0.5, "DBE": 3.0, "DBE-O": -2.0,
                             "DBE-OC": -0.2, "AI": 0.0, "AI_mod": 0.0, "NOSC": 0.5,
                             "CRAM": False, "class_laszakovits": "x", "square": "D01"}}])
    assert set(f.columns) == set(FORMULAS_COLUMNS)
    validate_formulas(f)                     # один состав при z=1 и z=2 — не дубликат
    bad = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="formula, charge"):
        validate_formulas(bad)


def test_mark_duplicates_pair():
    t = pd.DataFrame({
        "assigned": [True, True, True], "formula": ["A", "A", "B"],
        "charge": [1, 2, 1], "intensity": [10.0, 5.0, 7.0]})
    d = mark_duplicates(t)
    assert not d.any()                       # A@1 и A@2 — разные ионы
    t.loc[2, "formula"] = "A"
    t.loc[2, "charge"] = 1
    d = mark_duplicates(t)
    assert d.tolist() == [False, False, True]


def test_tmds_enrich_z1_with_c13():
    anchors = [(10, 16), (11, 18), (13, 22), (15, 26)]
    T = _table(anchors, target=(12, 20))
    params = TmdsParams(c13_filter=True, p=0.1, max_anchors=100)
    out, rep = enrich_by_tmds(T, params, sign="-", charge_max=2)
    assert rep["added"] == 1 and rep["status"] == "ok"
    row = out.iloc[-1]
    assert bool(row["assigned"]) and row["formula"] == "C12H20O5" and int(row["charge"]) == 1
    assert abs(float(row["err_ppm"])) < 0.01


def test_tmds_z2_neutral_difference():
    anchors = [(10, 16), (11, 18), (13, 22), (15, 26)]
    T = _table(anchors, target=(12, 20), target_z=2)
    # якоря при z=2: пересобираем их m/z и ¹³C-сателлиты
    shift = ion_shift("-")
    for i, (c, h) in enumerate(anchors):
        f = _lib_row(c, h)
        T.loc[2 * i, "mz_cal"] = f["mass"] / 2 - shift
        T.loc[2 * i, "charge"] = 2
        T.loc[2 * i, "theo_mz"] = f["mass"] / 2 - shift
        T.loc[2 * i + 1, "mz_cal"] = (f["mass"] + C13_DELTA) / 2 - shift
    params = TmdsParams(c13_filter=True, p=0.1, max_anchors=100)
    out, rep = enrich_by_tmds(T, params, sign="-", charge_max=2)
    assert rep["added"] == 1
    row = out.iloc[-1]
    assert row["formula"] == "C12H20O5" and int(row["charge"]) == 2
    theo = _lib_row(12, 20)["mass"] / 2 - shift
    assert abs(float(row["theo_mz"]) - theo) < 1e-9


def test_tmds_max_anchors():
    anchors = [(10, 16), (11, 18), (12, 20), (13, 22), (14, 24), (15, 26)]
    T = _table(anchors, target=(16, 28))
    params = TmdsParams(c13_filter=False, p=0.1, max_anchors=3)
    _, rep = enrich_by_tmds(T, params, sign="-", charge_max=1)
    assert rep["anchors_used"] <= 3


def test_tmds_fallback_without_c13():
    anchors = [(10, 16), (11, 18), (13, 22)]
    T = _table(anchors, target=(12, 20), satellites=False)
    params = TmdsParams(c13_filter=True, p=0.1, max_anchors=100)
    out, rep = enrich_by_tmds(T, params, sign="-", charge_max=1)
    assert rep["status"] == "too_few_c13_anchors" and rep["added"] == 0
    assert int(out["assigned"].sum()) == int(T["assigned"].sum())


def test_table_tmds_auto_pipeline(tmp_path):
    make_peaks(0)[["mass", "intensity"]].to_csv(tmp_path / "p.csv", index=False)
    T, F, qc = process_spectrum(tmp_path / "p.csv", PipelineParams(), name="p",
                               recipe="peaks_table_tmds_auto_2026")
    assert "assign.tmds_auto" in qc["steps"]
    assert len(F) > 0 and "charge" in F.columns
    validate_formulas(F)
    assert qc["tmds"]["status"] in {"ok", "too_few_c13_anchors", "empty_tmds",
                                    "no_diff_formulas"}


def test_enrichment_recipe_order(tmp_path):
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    cfg = resolve_config(PEAKS_TABLE_TMDS_2026, reg)
    names = [f"{s.stage}.{s.algorithm}" for s in cfg.steps]
    assert names.index("assign.nearest") < names.index("assign.tmds")
    check_pipeline(cfg, kind="table")
    make_peaks(0)[["mass", "intensity"]].to_csv(tmp_path / "p.csv", index=False)
    T, F, qc = process_spectrum(tmp_path / "p.csv", PipelineParams(), name="p",
                               recipe="peaks_table_tmds_2026")
    assert "assign.tmds" in qc["steps"]
    assert qc["tmds"]["status"] in {"ok", "too_few_c13_anchors", "empty_tmds",
                                    "no_diff_formulas"}
