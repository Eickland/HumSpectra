"""Графики и историческое сглаживание."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg", force=True)

from HumSpectra import ultraviolet as uv


def test_plot_uv_returns_axes(exponential_spectrum):
    ax = uv.plot_uv(exponential_spectrum)
    assert ax is not None
    assert len(ax.lines) == 1


def test_plot_uv_norm_by_toc(spectrum_factory):
    spectrum = spectrum_factory(
        1.2 * np.exp(-0.017 * (np.arange(240.0, 701.0) - 250.0)),
        recall=True,
        TOC=2.0,
    )
    ax = uv.plot_uv(spectrum, norm_by_TOC=True)
    assert "SUVA" in ax.get_ylabel()


def test_plot_uv_norm_by_toc_requires_attr(exponential_spectrum):
    with pytest.raises(KeyError):
        uv.plot_uv(exponential_spectrum, norm_by_TOC=True)


def test_smooth_uv_spectrum_reduces_spike(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    values = np.exp(-0.02 * (wavelength - 240.0))
    spiked = values.copy()
    spike_index = int(np.argmin(np.abs(wavelength - 320.0)))
    spiked[spike_index] += 1.0
    spectrum = spectrum_factory(spiked, wavelength=wavelength)

    smoothed = uv.smooth_uv_spectrum(spectrum)

    assert smoothed.shape == spectrum.shape
    assert smoothed.columns.tolist() == spectrum.columns.tolist()
    assert smoothed.iloc[spike_index, 0] < spectrum.iloc[spike_index, 0]
    # вдали от дефекта значения не должны сильно меняться
    assert smoothed.iloc[5, 0] == pytest.approx(spectrum.iloc[5, 0], rel=0.05)
