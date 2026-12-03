"""recommended_2026, load-model integration и A/B калибровок."""
import pytest

from HumSpectra.mass_spectra.pipeline.core import Registry, RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026, RECOMMENDED_2026
from HumSpectra.mass_spectra.pipeline.run import run_batch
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


@pytest.fixture(scope="module")
def recommended_config(registry):
    return resolve_config(RECOMMENDED_2026, registry)


def _auto_config(registry):
    steps = tuple(StepConfig(stage="calibrate", algorithm="auto", params={})
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    return resolve_config(RunConfig(recipe="auto", steps=steps), registry)


def test_run_batch_recommended(tmp_path):
    pytest.importorskip("pyopenms")
    synth = generate(SCENARIOS["cho_easy"])
    src = tmp_path / "data" / "S1"; src.mkdir(parents=True)
    synth.write_mzml(src / "S1.mzML")
    res = run_batch(tmp_path / "data", tmp_path / "out", recipe="recommended_2026",
                    provenance=False)
    assert len(res["qc"]) == 1
    assert res["qc"].iloc[0]["final_formulas"] > 0


def test_recommended_recipe(registry, recommended_config):
    step = recommended_config.step("calibrate", "composite")
    assert step.params["load_ppm"] == 0.0
    assert step.params["use_sigma_curve"] is True


def test_recommended_matches_on_big_offset(registry, recommended_config, tmp_path):
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    _, F, qc = run_spectrum(str(mzml), recommended_config, registry, name="big_offset")
    assert len(F) == 250
    assert qc["quality"] == "good"
    assert qc["calibration"]["kind"] == "composite"


def test_load_model_used(registry, tmp_path):
    steps = tuple(StepConfig(stage="calibrate", algorithm="composite",
                             params={"load_ppm": None, "sigma_bins": 4})
                  if s.stage == "calibrate" else s for s in CLASSIC_2026.steps)
    cfg = resolve_config(RunConfig(recipe="load_model", steps=steps), registry)
    synth = generate(SCENARIOS["big_offset"])
    mzml = tmp_path / "big_offset.mzML"
    synth.write_mzml(mzml)
    _, F, qc = run_spectrum(str(mzml), cfg, registry, name="big_offset",
                            tic_per_scan=1e9,
                            load_model={"a": 6.0, "b": 0.0, "ref": 1e9})
    assert qc["calibration"]["load_ppm"] == 6.0
    assert qc["calibration"]["load_source"] == "model"
    assert len(F) == 250


@pytest.mark.parametrize("name,auto_expected", [
    ("big_offset", "composite"),
    ("series_offset", "composite"),
    ("dom_like", "composite"),
])
def test_ab_table(name, auto_expected, registry, hough_config, recommended_config, tmp_path):
    synth = generate(SCENARIOS[name])
    mzml = tmp_path / f"{name}.mzML"
    synth.write_mzml(mzml)
    rows = {}
    qcs = {}
    for label, cfg in (("hough", hough_config), ("composite", recommended_config),
                       ("auto", _auto_config(registry))):
        _, F, qc = run_spectrum(str(mzml), cfg, registry, name=name)
        rows[label] = (len(F), qc["quality"], qc["assigned"])
        qcs[label] = qc
    assert rows["composite"][0] >= 0.9 * rows["hough"][0]
    assert rows["auto"][0] >= 0.9 * rows["hough"][0]
    assert qcs["auto"]["calibration"]["selected"] == auto_expected
    assert rows["auto"][1] in ("good", "reduced mass accuracy") or name == "dom_like"
