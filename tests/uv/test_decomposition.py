"""Гауссова декомпозиция: восстановление полос и выбор числа компонент."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_recovers_two_components(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    rng = np.random.default_rng(0)
    values = (
        0.9 * np.exp(-0.02 * (wavelength - 240.0))
        + 0.20 * np.exp(-0.5 * ((wavelength - 310.0) / 18.0) ** 2)
        + 0.10 * np.exp(-0.5 * ((wavelength - 380.0) / 26.0) ** 2)
    )
    values = values + rng.normal(0.0, 2e-3, size=values.size)
    spectrum = spectrum_factory(values, wavelength=wavelength)

    result = uv.gaussian_decomposition(spectrum, wl_min=250, wl_max=450, max_components=3)

    assert result["n_components"] == 2
    assert result["r2"] > 0.999
    assert result["S"] == pytest.approx(0.02, rel=0.1)

    centers = sorted(result["components"]["center_nm"].tolist())
    assert centers[0] == pytest.approx(310.0, abs=6.0)
    assert centers[1] == pytest.approx(380.0, abs=6.0)

    amplitudes = sorted(result["components"]["amplitude"].tolist(), reverse=True)
    assert amplitudes[0] == pytest.approx(0.20, rel=0.25)
    assert amplitudes[1] == pytest.approx(0.10, rel=0.25)


def test_pure_exponential_needs_no_components(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(0.9 * np.exp(-0.02 * (wavelength - 240.0)),
                                wavelength=wavelength)

    result = uv.gaussian_decomposition(spectrum, wl_min=250, wl_max=450, max_components=3)

    assert result["n_components"] == 0
    assert result["components"].empty
    assert result["S"] == pytest.approx(0.02, rel=1e-4)


def test_output_shapes_and_columns(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    spectrum = spectrum_factory(0.9 * np.exp(-0.02 * (wavelength - 240.0))
                                + 0.2 * np.exp(-0.5 * ((wavelength - 320.0) / 20.0) ** 2),
                                wavelength=wavelength)
    result = uv.gaussian_decomposition(spectrum, wl_min=250, wl_max=400)

    assert set(result["components"].columns) == {"amplitude", "center_nm",
                                                 "sigma_nm", "area"}
    assert len(result["fit"]) == len(result["residual"]) == 151
    assert result["fit"].index.name == "wavelength"


def test_too_few_points_raises(spectrum_factory):
    spectrum = spectrum_factory([1.0, 0.9, 0.8], wavelength=[250.0, 251.0, 252.0])
    with pytest.raises(ValueError):
        uv.gaussian_decomposition(spectrum, wl_min=250, wl_max=252)
