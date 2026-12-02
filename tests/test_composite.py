"""Тесты композитной калибровки (этап 2.2)."""
import pytest

from HumSpectra.mass_spectra.pipeline.core import Registry, RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from synthetic_generator import generate
from synthetic_scenarios import SCENARIOS


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


@pytest.fixture(scope="module")
def hough_config(registry):
    return resolve_config(CLASSIC_2026, registry)


def _composite_config(registry, **params):
    steps = tuple(StepConfig(stage="calibrate", algorithm="composite", params=params)
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    return resolve_config(RunConfig(recipe="composite_test", steps=steps), registry)


def test_catalog_has_composite(registry):
    card = registry.get("calibrate", "composite")
    assert card.params_model.__name__ == "CompositeParams"
    schema = card.params_schema()["properties"]
    assert "load_ppm" in schema and "hough" in schema


def test_composite_zero_load_matches_hough(registry, hough_config, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    _, Fh, qh = run_spectrum(str(mzml), hough_config, registry, name="big_offset")
    _, Fc, qc = run_spectrum(str(mzml), _composite_config(registry, load_ppm=0.0),
                             registry, name="big_offset")
    assert len(Fc) == len(Fh)
    assert qc["assigned"] == qh["assigned"]
    assert qc["quality"] == qh["quality"]
    assert qc["calibration"]["load_ppm"] == 0.0
    assert qc["calibration"]["n"] == qh["calibration"]["n"]


def test_composite_load_correction(registry, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    cfg = _composite_config(registry, load_ppm=6.0)
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="big_offset")
    assert qc["calibration"]["load_ppm"] == 6.0
    assert qc["quality"] == "good"
    assert len(F) == 250
    assert len(qc["calibration"]["sigma_bins"]) >= 2
    assert qc["assign_tol_ppm"] >= 0.5


def test_composite_sigma_curve(registry, tmp_path):
    synth = generate(SCENARIOS["cho_easy"])
    mzml = tmp_path / "cho_easy.mzML"
    synth.write_mzml(mzml)
    cfg = _composite_config(registry, load_ppm=0.0, sigma_bins=4)
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="cho_easy")
    assert len(F) > 0
    assert len(qc["calibration"]["sigma_bins"]) >= 2
    assert 0.5 <= qc["assign_tol_ppm"] <= 1.0
