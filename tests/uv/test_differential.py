"""Дифференциальная абсорбция (DAS) и разложение на гауссовы полосы."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_das_is_a_difference_and_zeroed_at_reference(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    reference_values = 1.2 * np.exp(-0.020 * (wavelength - 250.0))
    perturbation = 0.05 * np.exp(-0.5 * ((wavelength - 316.0) / 22.0) ** 2)

    reference = spectrum_factory(reference_values, wavelength=wavelength)
    sample = spectrum_factory(reference_values + perturbation, wavelength=wavelength)

    das = uv.differential_absorbance(sample, reference)

    assert float(das.loc[700.0].iloc[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(das.loc[316.0].iloc[0]) == pytest.approx(0.05, rel=0.02)


def test_das_doc_normalization(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    reference_values = 1.0 * np.exp(-0.02 * (wavelength - 250.0))
    sample_values = 2.0 * reference_values

    reference = spectrum_factory(reference_values, wavelength=wavelength)
    sample = spectrum_factory(sample_values, wavelength=wavelength)

    das = uv.differential_absorbance(sample, reference,
                                     doc_sample=2.0, doc_ref=1.0,
                                     reference_wavelength=None)

    # 2·a/2 − a/1 = 0
    assert np.allclose(das.iloc[:, 0].to_numpy(), 0.0, atol=1e-12)


def test_das_without_reference_wavelength_keeps_offset(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    reference = spectrum_factory(1.0 * np.exp(-0.02 * (wavelength - 250.0)),
                                 wavelength=wavelength)
    sample = spectrum_factory(1.1 * np.exp(-0.02 * (wavelength - 250.0)),
                              wavelength=wavelength)

    das = uv.differential_absorbance(sample, reference, reference_wavelength=None)
    assert float(das.loc[700.0].iloc[0]) > 0.0


def test_das_requires_common_grid(spectrum_factory):
    first = spectrum_factory([1.0, 2.0], wavelength=[250.0, 260.0])
    second = spectrum_factory([1.0, 2.0], wavelength=[300.0, 310.0])

    with pytest.raises(ValueError):
        uv.differential_absorbance(first, second)


def test_fit_das_bands_recovers_amplitudes(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    reference_values = 1.2 * np.exp(-0.020 * (wavelength - 250.0))
    perturbation = (
        0.04 * np.exp(-0.5 * ((wavelength - 276.0) / 18.0) ** 2)
        + 0.07 * np.exp(-0.5 * ((wavelength - 316.0) / 20.0) ** 2)
    )

    reference = spectrum_factory(reference_values, wavelength=wavelength)
    sample = spectrum_factory(reference_values + perturbation, wavelength=wavelength)
    das = uv.differential_absorbance(sample, reference, reference_wavelength=700.0)

    result = uv.fit_das_bands(das)
    bands = result["bands"].set_index("center_nm")["amplitude"]

    assert result["r2"] > 0.99
    assert bands.loc[276.0] == pytest.approx(0.04, rel=0.15)
    assert bands.loc[316.0] == pytest.approx(0.07, rel=0.15)
    assert result["baseline"] is not None


def test_fit_das_bands_without_baseline(spectrum_factory):
    wavelength = np.arange(240.0, 701.0, 1.0)
    reference = spectrum_factory(np.ones_like(wavelength), wavelength=wavelength)
    sample = spectrum_factory(np.ones_like(wavelength)
                              + 0.05 * np.exp(-0.5 * ((wavelength - 316.0) / 20.0) ** 2),
                              wavelength=wavelength)
    das = uv.differential_absorbance(sample, reference, reference_wavelength=None)

    result = uv.fit_das_bands(das, with_baseline=False)
    assert result["baseline"] is None


def test_fit_das_bands_length_mismatch(spectrum_factory):
    das = spectrum_factory([0.0, 0.0], wavelength=[300.0, 310.0])
    with pytest.raises(ValueError):
        uv.fit_das_bands(das, centers=(276.0,), widths=(18.0, 20.0))
