"""Обработка УФ-спектров гуминовых веществ и растворённого органического вещества.

Пакет заменил монолитный ``HumSpectra.ultraviolet``. Публичный API сохранён:
``from HumSpectra import ultraviolet as uv; uv.calc_suva(...)`` работает как раньше.

Состав:

- :mod:`~HumSpectra.ultraviolet.base` — общие помощники (``as_series``, ``r2_score``);
- :mod:`~HumSpectra.ultraviolet.io` — чтение и форматирование файлов;
- :mod:`~HumSpectra.ultraviolet.baseline` — базовая линия и «нулевая точка»;
- :mod:`~HumSpectra.ultraviolet.descriptors` — отношения, интегралы, SUVA, E2/E3, E4/E6;
- :mod:`~HumSpectra.ultraviolet.slopes` — наклоны ``S``: лог-линейный и нелинейный (P0);
- :mod:`~HumSpectra.ultraviolet.decomposition` — гауссова декомпозиция (P0);
- :mod:`~HumSpectra.ultraviolet.differential` — DAS и её гауссовы полосы (P0);
- :mod:`~HumSpectra.ultraviolet.derivatives` — производные Савицкого-Голея (P0);
- :mod:`~HumSpectra.ultraviolet.smoothing` — историческое сглаживание;
- :mod:`~HumSpectra.ultraviolet.plotting` — графики.
"""

from __future__ import annotations

from .base import as_series, check_recall_flag, estimate_log_slope, frame_from, r2_score
from .baseline import als_baseline, apply_baseline, base_recall_uv, correct_baseline
from .decomposition import gaussian_decomposition
from .derivatives import derivative_spectrum
from .descriptors import (
    calc_B1_band,
    calc_B2_band,
    calc_ag,
    calc_cdom_descriptors,
    calc_differential_absorption_spectrum,
    calc_e2_e3,
    calc_e3_e4,
    calc_e4_e6,
    calc_integral_ratio_uv,
    calc_ir_2_18,
    calc_ir_19_20,
    calc_ir_4_5,
    calc_ir_7_8,
    calc_r280_460,
    calc_r412_547,
    calc_r412_670,
    calc_r460_560,
    calc_r490_555,
    calc_ratio_descriptor_uv,
    calc_single_density,
    calc_suva,
)
from .differential import (
    DAS_BAND_CENTERS,
    DAS_BAND_WIDTHS,
    differential_absorbance,
    fit_das_bands,
)
from .io import (
    add_toc_to_spectra,
    check_uv_spectra_type_by_path,
    read_csv_uv,
    read_excel_uv,
    standart_uv_formatting,
)
from .plotting import plot_uv
from .slopes import (
    calc_lambda_UV,
    calc_slope_ratio,
    calc_spectral_slope,
    fit_exponential_slope,
)
from .smoothing import smooth_uv_spectrum

__version__ = "0.9.0"

__all__ = [
    # base
    "as_series", "frame_from", "r2_score", "check_recall_flag", "estimate_log_slope",
    # io
    "read_csv_uv", "read_excel_uv", "standart_uv_formatting",
    "check_uv_spectra_type_by_path", "add_toc_to_spectra",
    # baseline
    "base_recall_uv", "als_baseline", "correct_baseline", "apply_baseline",
    # descriptors
    "calc_r490_555", "calc_r412_547", "calc_r412_670", "calc_r460_560",
    "calc_r280_460", "calc_ratio_descriptor_uv", "calc_integral_ratio_uv",
    "calc_ir_2_18", "calc_ir_19_20", "calc_ir_4_5", "calc_ir_7_8",
    "calc_e2_e3", "calc_e3_e4", "calc_e4_e6", "calc_single_density",
    "calc_suva", "calc_ag", "calc_B1_band", "calc_B2_band",
    "calc_cdom_descriptors", "calc_differential_absorption_spectrum",
    # slopes
    "calc_lambda_UV", "calc_spectral_slope",
    "fit_exponential_slope", "calc_slope_ratio",
    # decomposition
    "gaussian_decomposition",
    # differential
    "DAS_BAND_CENTERS", "DAS_BAND_WIDTHS",
    "differential_absorbance", "fit_das_bands",
    # derivatives / smoothing / plotting
    "derivative_spectrum", "smooth_uv_spectrum", "plot_uv",
]
