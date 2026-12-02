"""calibrate.reference_offset: карточка и сквозной путь бланка."""
import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline import PipelineParams, process_spectrum
from HumSpectra.mass_spectra.pipeline.core import Registry
from HumSpectra.mass_spectra.pipeline.library import cho_subset, formula_library
from HumSpectra.mass_spectra.pipeline.noise import local_noise
from HumSpectra.mass_spectra.pipeline.peak_calibration import calibrate_peaks
from HumSpectra.mass_spectra.pipeline.peaks import pick_peaks
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from synthetic_ftms import make_spectrum, write_mzml


def test_catalog_has_reference_offset():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    card = reg.get("calibrate", "reference_offset")
    assert card.params_model.__name__ == "ReferenceOffsetParams"
    assert "window_ppm" in card.params_schema()["properties"]


def test_reference_path_end_to_end(tmp_path):
    pytest.importorskip("pyopenms")
    mz, I, F, _ = make_spectrum(seed=17, n_formulas=300)
    ref = tmp_path / "ref.mzML"
    blank = tmp_path / "blank.mzML"
    write_mzml(ref, mz, I)
    write_mzml(blank, mz, I)

    noise, _, _ = local_noise(mz, I, 50.0)
    rpk = pick_peaks(mz, I, noise, sn=6.0)
    cho = cho_subset(formula_library())
    rmodel, _ = calibrate_peaks(rpk, cho)
    T, Fout, qc = process_spectrum(blank, PipelineParams(),
                                   reference=(rpk["mz"].to_numpy(), rmodel),
                                   name="blank")
    assert qc["calibration"]["kind"] == "reference_offset"
    assert qc["calibration"]["n_common"] > 10
    assert qc["quality"] == "blank"
    assert len(Fout) > 0
