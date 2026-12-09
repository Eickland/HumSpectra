"""Baseline и wavelet-пик-пикинг."""
import numpy as np
import pytest

from HumSpectra.mass_spectra.pipeline.baseline import estimate_baseline
from HumSpectra.mass_spectra.pipeline.peaks_wavelet import pick_peaks_wavelet
from HumSpectra.mass_spectra.pipeline.stages import (
    ALSBaselineParams, BaselineParams, PolyfitParams, RollingBaselineParams, SNIPParams,
    WaveletParams,
)


def test_baseline_cards(registry=None):
    from HumSpectra.mass_spectra.pipeline.core import Registry
    from HumSpectra.mass_spectra.pipeline.stages import load_catalog
    from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
    reg = Registry(); load_catalog(reg); load_runners(reg)
    for alg in ("lower_envelope", "rolling", "asls", "snip", "polyfit"):
        assert reg.get("baseline", alg).runner is not None


def _profile():
    mz = np.linspace(300.0, 500.0, 12000)
    I = np.full_like(mz, 100.0)
    for c in (350.0, 400.0, 450.0):
        I += 500.0 * np.exp(-0.5 * ((mz - c) / 0.02) ** 2)
    return mz, I


def test_baseline_rolling():
    mz, I = _profile()
    base = estimate_baseline(mz, I, RollingBaselineParams(window_da=25, quantile=0.05))
    assert abs(float(np.median(base)) - 100.0) < 5.0
    assert float(np.median(I - base)) < 5.0


def test_wavelet_picks_three_peaks():
    mz, I = _profile()
    noise = np.full_like(I, 1.0)
    peaks = pick_peaks_wavelet(mz, I - 100.0, noise, WaveletParams(sn=10, max_scale=8))
    assert len(peaks) >= 3
    for c in (350.0, 400.0, 450.0):
        assert (np.abs(peaks.mz - c) < 0.1).any()


def test_asls_baseline():
    mz, I = _profile()
    base = estimate_baseline(mz, I, ALSBaselineParams(iterations=3))
    assert base.shape == I.shape
    assert np.isfinite(base).all()


def test_snip_baseline():
    mz, I = _profile()
    base = estimate_baseline(mz, I, SNIPParams(iterations=40))
    assert base.shape == I.shape
    assert abs(float(np.median(base)) - 100.0) < 15.0


def test_polyfit_baseline():
    mz, I = _profile()
    base = estimate_baseline(mz, I, PolyfitParams(window_da=25, order=3))
    assert base.shape == I.shape
    assert np.isfinite(base).all()
    assert abs(float(np.median(base)) - 100.0) < 10.0


def test_wavelet_recipe_end_to_end(tmp_path):
    pytest.importorskip("pyopenms")
    from HumSpectra.mass_spectra.pipeline.core import Registry, resolve_config
    from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
    from HumSpectra.mass_spectra.pipeline.recipes import WAVELET_2026
    from HumSpectra.mass_spectra.pipeline.stages import load_catalog
    from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
    from synthetic_generator import generate
    from synthetic_scenarios import SCENARIOS

    reg = Registry(); load_catalog(reg); load_runners(reg)
    cfg = resolve_config(WAVELET_2026, reg)
    synth = generate(SCENARIOS["cho_easy"])
    mzml = tmp_path / "wavelet.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), cfg, reg, name="wavelet")
    assert len(T) > 0
    assert qc["calibration"]["n"] > 0
