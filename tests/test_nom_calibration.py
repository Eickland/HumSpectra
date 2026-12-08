"""Калибровка NOMspectra до assign (`calibrate/nomspectra_error`).

[NOM-EXT] ``ErrorTable`` NOMspectra → ``CalibrationModel`` HumSpectra:
``mz_cal = mz/(1+ppm·1e-6)``, поправка NOM берётся с обратным знаком.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.core.config import RunConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.nomspectra.bridge import error_table_to_model
from HumSpectra.mass_spectra.pipeline.nomspectra.recal import ErrorTable, recallibrate
from HumSpectra.mass_spectra.pipeline.nomspectra.spectrum import NomSpectrum
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import (
    CLASSIC_NOMCAL_2026, PEAKS_TABLE_NOMCAL_2026,
)
from HumSpectra.mass_spectra.pipeline.run import PipelineParams, process_spectrum
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.dependencies import check_pipeline
from HumSpectra.mass_spectra.pipeline.stages.params import NomCalibrationParams
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from test_nomspectra_port import make_peaks


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


@pytest.fixture(scope="module")
def peaks_csv(tmp_path_factory):
    d = tmp_path_factory.mktemp("nomcal")
    path = d / "peaks.csv"
    make_peaks(0)[["mass", "intensity"]].to_csv(path, index=False)
    return path


def test_error_table_to_model_sign_and_clip():
    table = pd.DataFrame({"mass": [200.0, 300.0, 400.0], "ppm": [2.0, -1.0, 0.5]})
    model = error_table_to_model(table, "clip")
    assert np.allclose(model([200, 300, 400]), [-2.0, 1.0, -0.5])
    assert np.allclose(model([100, 500]), [-2.0, -0.5])       # clip за краями
    linear = error_table_to_model(table, "linear")
    assert float(linear(250)) == pytest.approx(-0.5)     # между -2 (200) и +1 (300)
    with pytest.raises(ValueError):
        error_table_to_model(pd.DataFrame(columns=["mass", "ppm"]))


def test_recalibration_matches_nomspectra():
    """Применение модели = NOM ``recallibrate`` (с точностью интерполяции)."""
    peaks = make_peaks(0)[["mass", "intensity"]].head(80).reset_index(drop=True)
    spec = NomSpectrum(table=peaks.copy())
    err = ErrorTable(pd.DataFrame({"mass": [100.0, 600.0], "ppm": [2.0, 2.0]}))
    model = error_table_to_model(err.table, "clip")
    mz = peaks["mass"].to_numpy(float)
    mz_cal = mz / (1.0 + model(mz) * 1e-6)
    rec = recallibrate(spec, error_table=err, draw=False)
    np.testing.assert_allclose(np.sort(mz_cal), np.sort(rec.table["mass"].to_numpy(float)),
                               rtol=1e-10)


def test_recipe_order_and_qc(registry, peaks_csv):
    cfg = resolve_config(PEAKS_TABLE_NOMCAL_2026, registry)
    steps = [f"{s.stage}.{s.algorithm}" for s in cfg.steps]
    assert steps.index("calibrate.nomspectra_error") < steps.index("assign.nearest")
    check_pipeline(cfg, kind="table", source=str(peaks_csv))

    T, F, qc = process_spectrum(peaks_csv, PipelineParams(), name="t",
                               recipe="peaks_table_nomcal_2026")
    assert len(F) > 0
    calib = qc["calibration"]
    assert calib["kind"] == "nomspectra_error"
    assert calib["method"] == "assign"
    assert calib["n"] > 0
    assert "calib_ppm" in T.columns and "mz_cal" in T.columns
    assert np.isfinite(T["calib_ppm"]).all()


def test_classic_recipe_exists(registry):
    cfg = resolve_config(CLASSIC_NOMCAL_2026, registry)
    calibrate = next(s for s in cfg.steps if s.stage == "calibrate")
    assert calibrate.algorithm == "nomspectra_error"
    check_pipeline(cfg, kind="classic", source="sample.mzML")


def test_fallback_median(registry, peaks_csv, monkeypatch):
    """Вырожденный KDE → постоянная поправка по медиане ошибки приписывания."""
    def boom(*args, **kwargs):
        raise np.linalg.LinAlgError("singular covariance")
    monkeypatch.setattr(ErrorTable, "assign_error", staticmethod(boom))

    T, F, qc = process_spectrum(peaks_csv, PipelineParams(), name="t",
                               recipe="peaks_table_nomcal_2026")
    calib = qc["calibration"]
    assert calib["fallback"] is True
    assert calib["note"] and "LinAlgError" in calib["note"]
    assert len(F) > 0
    assert float(np.ptp(T["calib_ppm"].to_numpy(float))) <= 1e-9  # константа


def test_fallback_error_raises(registry, peaks_csv, monkeypatch):
    def boom(*args, **kwargs):
        raise np.linalg.LinAlgError("singular covariance")
    monkeypatch.setattr(ErrorTable, "assign_error", staticmethod(boom))

    steps = tuple(
        s.model_copy(update={"params": {**s.params, "fallback": "error"}})
        if s.stage == "calibrate" else s
        for s in PEAKS_TABLE_NOMCAL_2026.steps
    )
    cfg = resolve_config(RunConfig(recipe="nomcal-strict", steps=steps), registry)
    with pytest.raises(np.linalg.LinAlgError):
        run_spectrum(str(peaks_csv), cfg, registry, name="t")


def test_etalon_requires_path():
    with pytest.raises(Exception):
        NomCalibrationParams(method="etalon")


def test_bad_params():
    with pytest.raises(Exception):
        NomCalibrationParams(ppm=0)
    with pytest.raises(Exception):
        NomCalibrationParams(brutto_dict={"C": (10, 2)})
