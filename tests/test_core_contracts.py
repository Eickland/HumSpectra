"""Тесты core-контрактов и хэшей (этап 1.1)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.contracts import CONTRACTS_VERSION
from HumSpectra.mass_spectra.pipeline.core import (
    Artifact, CalibrationModel, FormulaTable, PeakTable, Spectrum, StepResult,
    canonical_json, hash_array, hash_arrays, hash_file, hash_frame, hash_json,
)

GOLDEN = Path(__file__).resolve().parent / "golden" / "classic_2026" / "cho_easy"


def test_canonical_json_sorts_keys():
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert canonical_json({"a": np.int64(2)}) == '{"a":2}'
    assert hash_json({"b": 1, "a": 2}) == hash_json({"a": 2, "b": 1})


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_hash_array_stable_and_type_sensitive():
    a = np.arange(10, dtype=np.float64)
    assert hash_array(a) == hash_array(a.copy())
    assert hash_array(a) != hash_array(a.astype(np.int64))
    assert hash_array(a) != hash_array(a.reshape(2, 5))
    assert hash_array(np.array([np.nan])) == hash_array(np.array([np.nan]))
    assert hash_array(np.array([-0.0])) == hash_array(np.array([0.0]))
    with pytest.raises(TypeError):
        hash_array(np.array([object()], dtype=object))


def test_hash_arrays_order_matters():
    a, b = np.arange(3.0), np.arange(3.0, 6.0)
    assert hash_arrays(a, b) != hash_arrays(b, a)
    assert hash_arrays(a, b) == hash_arrays(a.copy(), b.copy())


def test_hash_frame_order_independent():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    shuffled = df.iloc[[2, 0, 1]][["b", "a"]]
    assert hash_frame(df) == hash_frame(shuffled)
    assert hash_frame(df, sort_rows=False) != hash_frame(shuffled, sort_rows=False)
    changed = df.copy()
    changed.loc[0, "a"] = 99
    assert hash_frame(df) != hash_frame(changed)


def test_hash_frame_nan_and_missing():
    a = pd.DataFrame({"x": [1.0, np.nan], "s": ["a", None]})
    b = pd.DataFrame({"x": [np.nan, 1.0], "s": [None, "a"]})
    assert hash_frame(a) == hash_frame(b)


def test_hash_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert hash_file(p) == hash_file(p)
    p.write_bytes(b"abd")
    assert hash_file(p) == hash_file(p)
    assert len(hash_file(p)) == 64


def test_spectrum_validation_and_hash():
    mz = np.linspace(100, 200, 51)
    I = np.ones_like(mz)
    s = Spectrum(mz, I, {"polarity": "-"})
    assert len(s) == 51 and s.n_points == 51
    assert s.content_hash() == Spectrum(mz.copy(), I.copy()).content_hash()
    assert s.sha256() == Spectrum(mz, I, {"polarity": "-"}).sha256()
    assert s.sha256() != Spectrum(mz, I, {"polarity": "+"}).sha256()
    with pytest.raises(ValueError):
        Spectrum(mz[::-1], I)
    with pytest.raises(ValueError):
        Spectrum(mz, -I)


def test_calibration_model():
    m = CalibrationModel(kind="linear", params={"a": 1.0, "b": 0.0},
                         predict=lambda x: np.ones_like(x), report={"n": 10})
    assert np.allclose(m(np.array([100.0, 200.0])), 1.0)
    assert np.allclose(m.corrected(np.array([100.0])), 100.0 / (1 + 1e-6))
    assert m.sha256() == CalibrationModel("linear", {"b": 0.0, "a": 1.0},
                                          lambda x: x).sha256()
    assert m.sha256() != CalibrationModel("linear", {"a": 2.0}, lambda x: x).sha256()
    with pytest.raises(TypeError):
        CalibrationModel("x", {}, predict=None)


@pytest.mark.skipif(not (GOLDEN / "peaks.csv").exists(), reason="golden missing")
def test_peak_and_formula_tables():
    peaks = pd.read_csv(GOLDEN / "peaks.csv")
    formulas = pd.read_csv(GOLDEN / "formulas.csv")
    pt, ft = PeakTable(peaks), FormulaTable(formulas)
    assert pt.schema_version == CONTRACTS_VERSION
    assert pt.sha256() == PeakTable(peaks.sample(frac=1, random_state=1)).sha256()
    assert ft.sha256() == FormulaTable(formulas.sample(frac=1, random_state=1)).sha256()
    with pytest.raises(ValueError):
        PeakTable(peaks.drop(columns=["mz_raw"]))
    with pytest.raises(ValueError):
        FormulaTable(formulas.drop(columns=["formula"]))


def test_step_result_and_artifact():
    a = Artifact(kind="peaks_csv", path="peaks/x.csv", sha256="0" * 64, rows=10,
                 schema_version=CONTRACTS_VERSION)
    r = StepResult(output=None, metrics={"n": 1}, artifacts=[a])
    assert r.metrics["n"] == 1 and r.artifacts[0].kind == "peaks_csv"
    with pytest.raises(ValueError):
        Artifact(kind="", path="x", sha256="0" * 64)
    with pytest.raises(TypeError):
        StepResult(output=None, artifacts=["not-artifact"])
