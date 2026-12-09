"""Fused assign.chofit: масса-балансный CHOFIT-подобный assign."""
import numpy as np
import pytest

from HumSpectra.mass_spectra.pipeline.chofit import assign_chofit
from HumSpectra.mass_spectra.pipeline.core import Registry
from HumSpectra.mass_spectra.pipeline.library import ion_shift
from HumSpectra.mass_spectra.pipeline.stages import ChofitParams, load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners


def _mz(c, h, o, z=1):
    m = c * 12.0 + h * 1.00782503223 + o * 15.99491461957
    return m / z - ion_shift("-")


def test_catalog_card():
    reg = Registry(); load_catalog(reg); load_runners(reg)
    assert reg.get("assign", "chofit").runner is not None


def test_known_cho_formula():
    A = assign_chofit(np.array([_mz(20, 30, 10)]), ChofitParams())
    row = A.iloc[0]
    assert row.assigned
    assert row.formula == "C20H30O10"
    assert abs(row.err_ppm) < 0.01
    assert row.charge == 1


def test_charge_two():
    A = assign_chofit(np.array([_mz(20, 30, 10, z=2)]),
                      ChofitParams(charge_max=2))
    row = A.iloc[0]
    assert row.assigned
    # без изотопного паттерна заряд неоднозначен: z=1 и z=2 дают ту же массу
    assert row.charge in (1, 2)
    assert row.formula in ("C20H30O10", "C10H15O5")


def test_recipe_end_to_end(tmp_path):
    pytest.importorskip("pyopenms")
    from HumSpectra.mass_spectra.pipeline.core import resolve_config
    from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
    from HumSpectra.mass_spectra.pipeline.recipes import CHOFIT_2026
    from synthetic_generator import generate
    from synthetic_scenarios import SCENARIOS

    reg = Registry(); load_catalog(reg); load_runners(reg)
    cfg = resolve_config(CHOFIT_2026, reg)
    synth = generate(SCENARIOS["cho_easy"])
    mzml = tmp_path / "chofit.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), cfg, reg, name="chofit")
    assert len(T) > 0
    assert qc["assigned"] > 0
