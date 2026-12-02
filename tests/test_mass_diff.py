"""Тесты масс-разностной калибровки (этап 2.1)."""
import json

import pytest
from pydantic import ValidationError

from HumSpectra.mass_spectra.pipeline.core import Registry, RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026
from HumSpectra.mass_spectra.pipeline.stages import MassDiffParams, load_catalog
from HumSpectra.mass_spectra.pipeline.stages.calibrate_mass_diff import (
    FRAGMENT_SETS, resolve_fragments,
)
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


@pytest.fixture(scope="module")
def mass_diff_config(registry):
    steps = tuple(StepConfig(stage="calibrate", algorithm="mass_diff", params={})
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    return resolve_config(RunConfig(recipe="mass_diff_test", steps=steps), registry)


def test_catalog_has_mass_diff(registry):
    card = registry.get("calibrate", "mass_diff")
    assert card.params_model.__name__ == "MassDiffParams"
    assert "strong_sn" in card.params_schema()["properties"]


def test_mass_diff_recovers_series_error(registry, mass_diff_config, tmp_path):
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series_offset.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), mass_diff_config, registry, name="series_offset")
    cal = qc["calibration"]
    assert cal["fallback"] is False
    assert cal["a"] == pytest.approx(5.0, abs=0.5)
    assert cal["b"] == pytest.approx(1.0, abs=0.2)
    assert qc["quality"] == "good"
    assert len(F) > 250


def test_mass_diff_vs_hough_series(registry, hough_config, mass_diff_config, tmp_path):
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series_offset.mzML"
    synth.write_mzml(mzml)
    _, Fh, qh = run_spectrum(str(mzml), hough_config, registry, name="series_offset")
    _, Fm, qm = run_spectrum(str(mzml), mass_diff_config, registry, name="series_offset")
    assert len(Fm) >= 0.9 * len(Fh)
    assert qm["quality"] == "good"


def test_mass_diff_fallback_without_series(registry, mass_diff_config, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), mass_diff_config, registry, name="big_offset")
    assert qc["calibration"]["fallback"] is True
    assert qc["quality"] == "poor"


def test_fragment_sets_available(registry):
    card = registry.get("calibrate", "mass_diff")
    enum = card.params_schema()["properties"]["fragment_set"]["enum"]
    assert set(enum) == {"dom", "dom_ns", "lignosulfonate", "custom", "file"}
    names, masses, meta = resolve_fragments(MassDiffParams(fragment_set="lignosulfonate"))
    assert "SO3" in names
    assert len(names) == len(masses)
    assert meta == {}
    assert set(FRAGMENT_SETS) >= {"dom", "dom_ns", "lignosulfonate", "custom"}


def test_invalid_custom_fragments():
    with pytest.raises(ValidationError):
        MassDiffParams(fragment_set="custom", custom_diffs={"CH2": 14.0})
    with pytest.raises(ValidationError):
        MassDiffParams(custom_diffs={"CH2": 14.0})


def test_custom_fragments_pipeline(registry, tmp_path):
    params = {"fragment_set": "custom",
              "custom_diffs": {"CH2": 14.01565006, "O": 15.99491462},
              "min_pairs": 100, "min_bin_pairs": 10, "min_recurrence": 2}
    steps = tuple(StepConfig(stage="calibrate", algorithm="mass_diff", params=params)
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    cfg = resolve_config(RunConfig(recipe="custom_md", steps=steps), registry)
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="series_offset")
    cal = qc["calibration"]
    assert cal["fallback"] is False
    assert cal["fragment_set"] == "custom"
    assert cal["a"] == pytest.approx(5.0, abs=0.5)
    assert cal["b"] == pytest.approx(1.0, abs=0.2)
    assert len(F) > 250


def _file_config(registry, path, **extra):
    params = {"fragment_set": "file", "fragments_file": str(path),
              "min_pairs": 100, "min_bin_pairs": 10, "min_recurrence": 2, **extra}
    steps = tuple(StepConfig(stage="calibrate", algorithm="mass_diff", params=params)
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    return resolve_config(RunConfig(recipe="file_md", steps=steps), registry)


def test_file_fragments_json(registry, tmp_path):
    path = tmp_path / "fragments.json"
    path.write_text(json.dumps({"CH2": 14.01565006, "O": 15.99491462}), encoding="utf-8")
    cfg = _file_config(registry, path)
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="series")
    cal = qc["calibration"]
    assert cal["fragment_set"] == "file"
    assert cal["fallback"] is False
    assert len(cal["fragments_sha256"]) == 64
    assert cal["a"] == pytest.approx(5.0, abs=0.5)


def test_file_fragments_csv(registry, tmp_path):
    path = tmp_path / "fragments.csv"
    path.write_text("name,mass\nCH2,14.01565006\nO,15.99491462\n", encoding="utf-8")
    cfg = _file_config(registry, path)
    synth = generate(SCENARIOS["series_offset"])
    mzml = tmp_path / "series.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="series")
    assert qc["calibration"]["fallback"] is False


def test_file_fragments_validation(tmp_path):
    with pytest.raises(ValidationError):
        MassDiffParams(fragment_set="file")
    with pytest.raises(ValidationError):
        MassDiffParams(fragment_set="dom", fragments_file="x.json")
    with pytest.raises(ValueError):
        resolve_fragments(MassDiffParams(fragment_set="file",
                                         fragments_file=str(tmp_path / "missing.json")))
