"""Наклоны: legacy-две точки, NLS с доверительным интервалом, SR и кривизна."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_legacy_two_point_slope(exponential_spectrum):
    slope = uv.calc_spectral_slope(exponential_spectrum.iloc[:, 0], 275, 295)
    assert slope == pytest.approx(0.017, rel=1e-6)


def test_calc_lambda_uv_returns_inverse_slope(exponential_spectrum):
    wavelength = uv.calc_lambda_UV(exponential_spectrum, 450, 550)
    assert wavelength == pytest.approx(1.0 / 0.017, rel=1e-4)


def test_nls_slope_recovers_known_value(exponential_spectrum):
    result = uv.fit_exponential_slope(exponential_spectrum, 275, 295)

    assert result["S"] == pytest.approx(0.017, rel=0.01)
    assert result["r2"] > 0.999
    assert result["n"] == 21
    assert result["with_offset"] is False
    assert result["S_stderr"] < 1e-3


def test_nls_slope_auto_offset_for_wide_range(spectrum_factory):
    wavelength = np.arange(240.0, 701.0)
    values = 1.2 * np.exp(-0.021 * (wavelength - 250.0)) + 0.05
    spectrum = spectrum_factory(values, wavelength=wavelength)

    result = uv.fit_exponential_slope(spectrum, 300, 500)
    assert result["with_offset"] is True
    assert result["S"] == pytest.approx(0.021, rel=0.02)
    assert result["K"] == pytest.approx(0.05, abs=0.01)


def test_nls_slope_without_offset(spectrum_factory):
    spectrum = spectrum_factory(1.2 * np.exp(-0.017 * (np.arange(240.0, 701.0) - 250.0)))
    result = uv.fit_exponential_slope(spectrum, 275, 295, with_offset=False)

    assert result["S"] == pytest.approx(0.017, rel=0.01)
    assert result["K"] == 0.0


def test_nls_slope_bootstrap_interval(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    rng = np.random.default_rng(2)
    values = 1.2 * np.exp(-0.017 * (wavelength - 250.0))
    values = values * (1.0 + rng.normal(0.0, 2e-3, size=values.size))
    spectrum = spectrum_factory(values, wavelength=wavelength)

    result = uv.fit_exponential_slope(spectrum, 275, 295, n_boot=30, random_state=1)
    low, high = result["S_ci"]
    assert low < result["S"] < high
    assert 0.0 < low < high < 0.1


def test_nls_slope_scale_invariance(exponential_spectrum, spectrum_factory):
    doubled = spectrum_factory(2.0 * exponential_spectrum.iloc[:, 0].to_numpy())
    base = uv.fit_exponential_slope(exponential_spectrum, 275, 295)
    scaled = uv.fit_exponential_slope(doubled, 275, 295)

    assert scaled["S"] == pytest.approx(base["S"], rel=1e-9)


def test_nls_slope_rejects_short_range(exponential_spectrum):
    with pytest.raises(ValueError):
        uv.fit_exponential_slope(exponential_spectrum, 500, 501)


def test_slope_ratio_and_curvature(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    breakpoint = 330.0
    values = np.where(
        wavelength < breakpoint,
        np.exp(-0.015 * (wavelength - 275.0)),
        np.exp(-0.015 * (breakpoint - 275.0)) * np.exp(-0.025 * (wavelength - breakpoint)),
    )
    frame = spectrum_factory(values, wavelength=wavelength)

    result = uv.calc_slope_ratio(frame)
    assert result["S_short"] == pytest.approx(0.015, rel=0.02)
    assert result["S_long"] == pytest.approx(0.025, rel=0.02)
    assert result["SR"] == pytest.approx(0.6, rel=0.05)
    assert result["curvature"] > 0
