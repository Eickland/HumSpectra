"""Производные Савицкого-Голея."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_derivative_of_linear_spectrum_is_constant(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(0.001 * wavelength, wavelength=wavelength)

    derivative = uv.derivative_spectrum(spectrum, order=1, window_length=11, polyorder=3)

    assert np.allclose(derivative.iloc[:, 0].to_numpy(), 0.001, atol=1e-8)


def test_derivative_order_and_name(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(np.exp(-0.02 * (wavelength - 240.0)),
                                wavelength=wavelength)

    second = uv.derivative_spectrum(spectrum, order=2)
    assert second.columns[0] == "d2A"
    assert len(second) == len(spectrum)


def test_derivative_normalization(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(np.exp(-0.02 * (wavelength - 240.0)),
                                wavelength=wavelength, sample_id="S1")

    derivative = uv.derivative_spectrum(spectrum, order=2, normalize=True)
    assert np.max(np.abs(derivative.iloc[:, 0])) == pytest.approx(1.0)
    assert derivative.attrs.get("sample_id") == "S1"


def test_derivative_invalid_arguments(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(np.exp(-0.02 * (wavelength - 240.0)),
                                wavelength=wavelength)

    with pytest.raises(ValueError):
        uv.derivative_spectrum(spectrum, order=0)
    with pytest.raises(ValueError):
        uv.derivative_spectrum(spectrum, window_length=10)
    with pytest.raises(ValueError):
        uv.derivative_spectrum(spectrum, window_length=5, polyorder=5)
