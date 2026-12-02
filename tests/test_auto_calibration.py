"""Явная цепочка calibrate.auto (этап 2.3)."""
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


def _auto_config(registry, **params):
    steps = tuple(StepConfig(stage="calibrate", algorithm="auto", params=params)
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    return resolve_config(RunConfig(recipe="auto_test", steps=steps), registry)


def test_catalog_has_auto(registry):
    card = registry.get("calibrate", "auto")
    assert card.params_model.__name__ == "AutoParams"
    assert "cho_min" in card.params_schema()["properties"]


def test_auto_selects_composite(registry, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    cfg = _auto_config(registry, cho_min=30, composite={"load_ppm": 0.0})
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="big_offset")
    assert qc["calibration"]["selected"] == "composite"
    assert qc["calibration"]["fallback_from"] is None
    assert len(F) == 250


def test_auto_falls_back_to_mass_diff(registry, tmp_path):
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series_offset.mzML"
    synth.write_mzml(mzml)
    cfg = _auto_config(registry, cho_min=10000)
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="series_offset")
    assert qc["calibration"]["selected"] == "mass_diff"
    assert qc["calibration"]["fallback_from"] == "composite"
    assert len(F) > 250


def test_auto_none_when_both_fail(registry, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    cfg = _auto_config(registry, cho_min=10000)
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="big_offset")
    assert qc["calibration"]["selected"] == "none"
    assert qc["calibration"]["fallback_from"] == "mass_diff"
    assert qc["quality"] == "poor"
