"""Дескрипторы: отношения, интегралы, SUVA, E2/E3, E4/E6, CDOM."""

import numpy as np
import pandas as pd
import pytest

from HumSpectra import ultraviolet as uv


def test_single_density_and_suva(spectrum_factory):
    spectrum = spectrum_factory(
        1.2 * np.exp(-0.017 * (np.arange(240.0, 701.0) - 250.0)),
        recall=True,
        TOC=2.0,
    )
    a254 = float(spectrum.loc[254.0].iloc[0])

    assert uv.calc_single_density(spectrum, 254) == pytest.approx(a254)
    assert uv.calc_suva(spectrum) == pytest.approx(a254 / 2.0)
    assert uv.calc_suva(spectrum, toc=4.0) == pytest.approx(a254 / 4.0)


def test_suva_requires_toc(spectrum_factory):
    spectrum = spectrum_factory(
        1.2 * np.exp(-0.017 * (np.arange(240.0, 701.0) - 250.0)), recall=True
    )
    with pytest.raises(KeyError):
        uv.calc_suva(spectrum)


def test_descriptors_require_recall_when_not_debug(spectrum_factory):
    spectrum = spectrum_factory(
        1.2 * np.exp(-0.017 * (np.arange(240.0, 701.0) - 250.0)),
        recall=False,
    )
    with pytest.raises(ValueError):
        uv.calc_suva(spectrum, debug=False, toc=1.0)
    with pytest.raises(ValueError):
        uv.calc_e2_e3(spectrum, debug=False)


def test_e2_e3_and_ratio_descriptor_are_same(exponential_spectrum):
    spectrum = exponential_spectrum
    a250 = float(spectrum.loc[250.0].iloc[0])
    a365 = float(spectrum.loc[365.0].iloc[0])

    assert uv.calc_e2_e3(spectrum) == pytest.approx(a250 / a365)
    assert uv.calc_ratio_descriptor_uv(spectrum, 250, 365) == pytest.approx(a250 / a365)


def test_e3_e4_legacy_semantics(exponential_spectrum):
    spectrum = exponential_spectrum
    a365 = float(spectrum.loc[365.0].iloc[0])
    a465 = float(spectrum.loc[465.0].iloc[0])

    # историческое поведение: A365/A465, не E3/E4 и не E4/E6
    assert uv.calc_e3_e4(spectrum) == pytest.approx(a365 / a465)


def test_e4_e6_semantics(exponential_spectrum):
    spectrum = exponential_spectrum
    a465 = float(spectrum.loc[465.0].iloc[0])
    a665 = float(spectrum.loc[665.0].iloc[0])

    assert uv.calc_e4_e6(spectrum) == pytest.approx(a465 / a665)


def test_fixed_ratio_descriptors(exponential_spectrum):
    spectrum = exponential_spectrum
    pairs = {
        "calc_r490_555": (490.0, 555.0),
        "calc_r412_547": (412.0, 547.0),
        "calc_r412_670": (412.0, 670.0),
        "calc_r460_560": (460.0, 560.0),
        "calc_r280_460": (280.0, 460.0),
    }
    for name, (w1, w2) in pairs.items():
        expected = float(spectrum.loc[w1].iloc[0]) / float(spectrum.loc[w2].iloc[0])
        assert getattr(uv, name)(spectrum) == pytest.approx(expected)


def test_integral_ratio_flat_spectrum(spectrum_factory):
    spectrum = spectrum_factory(np.ones_like(np.arange(240.0, 701.0)))
    ratio = uv.calc_integral_ratio_uv(
        spectrum, low_wv_left=350, low_wv_right=400,
        high_wv_left=250, high_wv_right=300,
    )
    assert ratio == pytest.approx(1.0)


def test_ir_wrappers_are_consistent(spectrum_factory):
    spectrum = spectrum_factory(np.ones_like(np.arange(200.0, 901.0)),
                                wavelength=np.arange(200.0, 901.0))
    assert uv.calc_ir_4_5(spectrum) == pytest.approx(1.0)
    assert uv.calc_ir_7_8(spectrum) == pytest.approx(1.0)
    assert uv.calc_ir_2_18(spectrum) == pytest.approx(1.0)
    assert uv.calc_ir_19_20(spectrum) == pytest.approx(1.0)


def test_calc_ag_uses_napierian_factor(exponential_spectrum):
    absorbance = exponential_spectrum.iloc[:, 0]
    ag = uv.calc_ag(absorbance, path_length_cm=1.0)

    assert ag.iloc[0] == pytest.approx(2.303 * absorbance.iloc[0] / 0.01)


def test_band_deviation_is_zero_for_pure_exponential(exponential_spectrum):
    ag = uv.calc_ag(exponential_spectrum.iloc[:, 0], 1.0)
    assert uv.calc_B1_band(ag) == pytest.approx(0.0, abs=1e-9)
    assert uv.calc_B2_band(ag) == pytest.approx(0.0, abs=1e-9)


def test_cdom_descriptors(exponential_spectrum):
    descriptors = uv.calc_cdom_descriptors(exponential_spectrum, path_length_cm=1.0)

    assert set(descriptors) >= {"ag_275", "ag_380", "S_275_295", "S_380_443",
                                "B1_prime", "B2_prime"}
    assert descriptors["S_275_295"] == pytest.approx(0.017, rel=1e-3)
    assert descriptors["S_380_443"] == pytest.approx(0.017, rel=1e-3)
    assert descriptors["B1_prime"] == pytest.approx(0.0, abs=1e-9)
    assert descriptors["ag_275"] > 0


def test_cdom_descriptors_with_doc(exponential_spectrum):
    descriptors = uv.calc_cdom_descriptors(
        exponential_spectrum, path_length_cm=1.0, doc_concentration=5.0
    )
    assert descriptors["ag_275_DOC"] == pytest.approx(descriptors["ag_275"] / 5.0)


def test_differential_absorption_spectrum_is_a_ratio(exponential_spectrum):
    ag = uv.calc_ag(exponential_spectrum.iloc[:, 0], 1.0)
    ratio = uv.calc_differential_absorption_spectrum(
        ag_series=ag, doc_concentration=2.0,
        reference_ag=ag * 0.5, reference_doc=4.0,
    )
    # (ag/2) / (0.5·ag/4) = 4 — это отношение, а не ΔA
    assert np.allclose(ratio.to_numpy(), 4.0)
