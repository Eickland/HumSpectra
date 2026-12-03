"""Базовая линия: legacy-сдвиг, нулевая точка, ALS."""

import numpy as np
import pytest

from HumSpectra import ultraviolet as uv


def test_als_baseline_follows_constant_background(wavelength):
    values = 0.3 + 0.4 * np.exp(-0.5 * ((wavelength - 320.0) / 15.0) ** 2)
    baseline = uv.als_baseline(values, lam=1e6, p=0.001)

    assert baseline.shape == values.shape
    assert np.allclose(baseline[:20], 0.3, atol=0.02)
    assert np.all(baseline <= values + 5e-3)


def test_als_baseline_short_input():
    assert np.array_equal(uv.als_baseline([1.0, 2.0]), np.zeros(2))


def test_null_point_zeroes_reference_wavelength(spectrum_factory):
    spectrum = spectrum_factory(
        1.2 * np.exp(-0.01 * (np.arange(240.0, 701.0) - 240.0)) + 0.02
    )
    corrected = uv.correct_baseline(spectrum, method="null_point", null_point=700.0)

    assert float(corrected.loc[700.0].iloc[0]) == pytest.approx(0.0, abs=1e-9)
    assert corrected.attrs["baseline"]["null_point"] == 700.0
    assert corrected.attrs["baseline"]["method"] == "null_point"


def test_correct_baseline_preserves_attrs(spectrum_factory):
    spectrum = spectrum_factory([1.0, 0.9, 0.8], wavelength=[690.0, 695.0, 700.0],
                                sample_id="S1")
    corrected = uv.correct_baseline(spectrum)

    assert corrected.attrs["sample_id"] == "S1"


def test_correct_baseline_invalid_method(spectrum_factory):
    spectrum = spectrum_factory([1.0, 0.9, 0.8], wavelength=[690.0, 695.0, 700.0])
    with pytest.raises(ValueError):
        uv.correct_baseline(spectrum, method="unknown")


def test_base_recall_uv_legacy_behaviour(spectrum_factory):
    spectrum = spectrum_factory([-0.1, 0.5, 1.0], wavelength=[240.0, 250.0, 260.0])
    recalled = uv.base_recall_uv(spectrum)

    assert recalled.attrs["recall"] is True
    # историческое поведение: сдвиг на 1.001·abs(min), а не вычитание нулевой точки
    assert float(recalled.iloc[0, 0]) == pytest.approx(0.0001, abs=1e-9)
    assert float(recalled.iloc[2, 0]) == pytest.approx(1.1001, abs=1e-9)


def test_apply_baseline_legacy_and_null_point(spectrum_factory):
    spectrum = spectrum_factory([0.5, 0.4, 0.2, -0.1],
                                wavelength=[600.0, 650.0, 690.0, 700.0])

    legacy = uv.apply_baseline(spectrum, method="legacy")
    assert legacy.attrs["recall"] is True
    assert float(legacy.iloc[3, 0]) == pytest.approx(0.0001, abs=1e-9)

    null_point = uv.apply_baseline(spectrum, method="null_point")
    assert null_point.attrs["recall"] is True
    assert float(null_point.iloc[3, 0]) == pytest.approx(0.0, abs=1e-12)
