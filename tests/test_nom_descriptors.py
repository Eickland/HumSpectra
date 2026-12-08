"""NOMspectra-дескрипторы в общем конструкторе (`descriptors/nomspectra_metrics`).

[NOM-EXT] Единый алгоритм: базовые дескрипторы HumSpectra + NOM-колонки
(`AI_nom`, `CRAM_nom`, `DBE_AI`, `CAI`, `Ke`, `KMD`, `class_nom`, `brutto`)
без отдельного NOM-пайплайна.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.contracts import FORMULAS_COLUMNS, validate_formulas
from HumSpectra.mass_spectra.pipeline.core.config import RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.descriptors import formula_metrics
from HumSpectra.mass_spectra.pipeline.nomspectra.bridge import nom_descriptors_from_formulas
from HumSpectra.mass_spectra.pipeline.recipes import PEAKS_TABLE_2026, PEAKS_TABLE_NOM_2026
from HumSpectra.mass_spectra.pipeline.run import PipelineParams, process_spectrum
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from test_nomspectra_port import make_peaks

EXTRA = ["AI_nom", "CRAM_nom", "DBE_AI", "CAI", "Ke", "KMD", "class_nom", "brutto"]


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


def _formulas() -> pd.DataFrame:
    return pd.DataFrame({
        "C": [10, 12, 9], "H": [16, 22, 4], "O": [5, 3, 6], "N": [0, 1, 0], "S": [0, 0, 0],
        "intensity": [10.0, 20.0, 30.0],
    })


def test_bridge_matches_nomspectra():
    """Мост считает те же значения, что NomSpectrum.calc_all_metrics."""
    from HumSpectra.mass_spectra.pipeline.nomspectra.spectrum import NomSpectrum

    F = _formulas()
    extras = nom_descriptors_from_formulas(F)  # how=None → laszakovits, как calc_all_metrics

    table = F[["C", "H", "O", "N", "S", "intensity"]].copy()
    table["assign"] = True
    table["charge"] = 1
    table["mass"] = 300.0
    nom = NomSpectrum(table=table).calc_all_metrics().table

    assert np.allclose(extras["DBE_AI"], nom["DBE_AI"])
    assert np.allclose(extras["CAI"], nom["CAI"])
    assert np.allclose(extras["AI_nom"], nom["AI_nom"])
    assert np.array_equal(extras["CRAM_nom"].astype(bool), nom["CRAM_nom"].astype(bool))
    assert np.allclose(extras["Ke"], nom["Ke"])
    assert np.allclose(extras["KMD"], nom["KMD"])
    assert list(extras["class_nom"]) == list(nom["class"])
    assert list(extras["brutto"]) == list(nom["brutto"])


def test_bridge_flags():
    extras = nom_descriptors_from_formulas(_formulas(), add_brutto=False, add_class=False)
    assert "brutto" not in extras.columns and "class_nom" not in extras.columns
    assert {"AI_nom", "CRAM_nom", "Ke", "KMD"} <= set(extras.columns)


def test_recipe_peaks_table_nom(tmp_path):
    peaks = make_peaks(0)
    path = tmp_path / "peaks.csv"
    peaks[["mass", "intensity"]].to_csv(path, index=False)
    T, F, qc = process_spectrum(path, PipelineParams(), name="t",
                               recipe="peaks_table_nom_2026")
    assert len(F) > 0
    assert set(FORMULAS_COLUMNS) <= set(F.columns)
    assert set(EXTRA) <= set(F.columns)
    validate_formulas(F)
    assert qc["nom_descriptors"] is not None
    assert "mean_AI_nom" in qc["nom_descriptors"]
    assert "classes" in qc["nom_descriptors"]
    assert qc["steps"][-1] == "descriptors.nomspectra_metrics"


def test_nomspectra_metrics_is_standalone_descriptors(tmp_path, registry):
    """Алгоритм работает как единственная стадия descriptors (без cleanup/isotopes)."""
    peaks = make_peaks(1)
    path = tmp_path / "peaks.csv"
    peaks[["mass", "intensity"]].to_csv(path, index=False)
    steps = tuple(
        StepConfig(stage="descriptors", algorithm="nomspectra_metrics", params={})
        if s.stage == "descriptors" else s
        for s in PEAKS_TABLE_2026.steps
        if s.stage in ("load", "library", "calibrate", "assign", "descriptors")
    )
    cfg = resolve_config(RunConfig(recipe="table-nom-min", steps=steps), registry)
    from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
    T, F, qc = run_spectrum(str(path), cfg, registry, name="t")
    assert len(F) > 0 and F["formula"].is_unique
    assert set(EXTRA) <= set(F.columns)
    validate_formulas(F)


def test_web_options_and_recipe(registry):
    """web-конструктор видит nomspectra_metrics как альтернативу descriptors."""
    from HumSpectra.mass_spectra.pipeline.web.app import _pipeline_options
    cards = {c.id: c for c in registry.list("descriptors")}
    options = _pipeline_options(cards["formula_metrics"], kind="table")
    assert {"formula_metrics", "nomspectra_metrics"} <= {o["id"] for o in options}
    options_classic = _pipeline_options(cards["formula_metrics"], kind="classic")
    assert {"formula_metrics", "nomspectra_metrics"} <= {o["id"] for o in options_classic}
