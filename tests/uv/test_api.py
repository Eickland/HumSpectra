"""Публичный API пакета и обратная совместимость со старым модулем."""

import HumSpectra.ultraviolet as uv


LEGACY_NAMES = [
    "base_recall_uv",
    "calc_r490_555",
    "calc_r412_547",
    "calc_r412_670",
    "calc_r460_560",
    "calc_r280_460",
    "calc_ratio_descriptor_uv",
    "calc_integral_ratio_uv",
    "calc_ir_2_18",
    "calc_ir_19_20",
    "calc_ir_4_5",
    "calc_ir_7_8",
    "calc_e2_e3",
    "calc_e3_e4",
    "calc_e4_e6",
    "calc_single_density",
    "calc_suva",
    "calc_lambda_UV",
    "calc_ag",
    "calc_spectral_slope",
    "calc_B1_band",
    "calc_B2_band",
    "calc_cdom_descriptors",
    "calc_differential_absorption_spectrum",
    "plot_uv",
    "read_csv_uv",
    "read_excel_uv",
    "standart_uv_formatting",
    "check_uv_spectra_type_by_path",
    "add_toc_to_spectra",
    "smooth_uv_spectrum",
]

P0_NAMES = [
    "als_baseline",
    "correct_baseline",
    "apply_baseline",
    "fit_exponential_slope",
    "calc_slope_ratio",
    "gaussian_decomposition",
    "differential_absorbance",
    "fit_das_bands",
    "derivative_spectrum",
]


def test_version():
    assert uv.__version__ == "0.9.0"


def test_legacy_api_is_preserved():
    missing = [name for name in LEGACY_NAMES if not hasattr(uv, name)]
    assert missing == []
    for name in LEGACY_NAMES:
        assert name in uv.__all__
        assert callable(getattr(uv, name))


def test_p0_api_is_available():
    missing = [name for name in P0_NAMES if not hasattr(uv, name)]
    assert missing == []
    for name in P0_NAMES:
        assert callable(getattr(uv, name))


def test_from_import_works():
    from HumSpectra.ultraviolet import calc_suva, fit_exponential_slope

    assert callable(calc_suva)
    assert callable(fit_exponential_slope)


def test_submodules_are_importable():
    from HumSpectra.ultraviolet import (
        baseline,
        decomposition,
        descriptors,
        differential,
        io,
        slopes,
    )

    assert descriptors.calc_suva is uv.calc_suva
    assert slopes.fit_exponential_slope is uv.fit_exponential_slope
    assert baseline.correct_baseline is uv.correct_baseline
    assert differential.DAS_BAND_CENTERS == uv.DAS_BAND_CENTERS
    assert decomposition.gaussian_decomposition is uv.gaussian_decomposition
    assert io.read_csv_uv is uv.read_csv_uv
