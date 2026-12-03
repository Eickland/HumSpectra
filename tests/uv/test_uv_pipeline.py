"""Интеграционный тест P0-конвейера на синтетическом «гуминовом» спектре."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_p0_pipeline_on_humic_spectrum(humic_spectrum):
    corrected = uv.correct_baseline(humic_spectrum, method="null_point")

    fit = uv.fit_exponential_slope(corrected, 275, 295)
    assert 0.0 < fit["S"] < 0.1
    assert fit["r2"] > 0.9

    ratio = uv.calc_slope_ratio(corrected)
    assert 0.0 < ratio["SR"] < 5.0

    decomposition = uv.gaussian_decomposition(corrected, 240, 600, max_components=3)
    assert decomposition["r2"] > 0.95

    centers = decomposition["components"]["center_nm"].tolist()
    assert any(abs(center - 278.0) < 10.0 for center in centers)

    derivative = uv.derivative_spectrum(corrected, order=2)
    assert np.isfinite(derivative.iloc[:, 0].to_numpy()).all()


def test_das_pipeline_on_perturbed_spectrum(humic_spectrum, spectrum_factory):
    correction = 0.03 * np.exp(
        -0.5 * ((np.asarray(humic_spectrum.index) - 316.0) / 20.0) ** 2
    )
    sample = spectrum_factory(
        humic_spectrum.iloc[:, 0].to_numpy() + correction,
        wavelength=humic_spectrum.index.to_numpy(),
    )

    das = uv.differential_absorbance(sample, humic_spectrum, reference_wavelength=700.0)
    bands = uv.fit_das_bands(das)

    assert bands["r2"] > 0.9
    amplitude = bands["bands"].set_index("center_nm")["amplitude"].loc[316.0]
    assert amplitude == pytest.approx(0.03, rel=0.2)
