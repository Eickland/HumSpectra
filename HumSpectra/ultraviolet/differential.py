"""Дифференциальная абсорбционная спектроскопия (DAS) и её гауссовы полосы."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame

from .base import as_series, r2_score

#: Положения полос DAS по Yan & Korshin (2014) и Zhang et al. (2025), нм.
DAS_BAND_CENTERS: Tuple[float, ...] = (203.0, 250.0, 276.0, 316.0, 358.0, 400.0)

#: Типичные полуширины тех же полос, нм (фиксируются, если ``fit_widths=False``).
DAS_BAND_WIDTHS: Tuple[float, ...] = (14.0, 18.0, 18.0, 20.0, 24.0, 30.0)

def differential_absorbance(sample: Any, reference: Any,
                            doc_sample: Optional[float] = None,
                            doc_ref: Optional[float] = None,
                            reference_wavelength: Optional[float] = 700.0,
                            column: Optional[str] = None) -> DataFrame:
    """Дифференциальный спектр поглощения ΔA(λ) (Korshin/Yan).

    ΔA(λ) = A_s(λ)/DOC_s − A_r(λ)/DOC_r, если заданы концентрации, иначе A_s − A_r.
    При ``reference_wavelength`` из спектра вычитается ΔA в этой точке, чтобы
    убрать остаточный сдвиг.

    :param sample: спектр образца
    :param reference: опорный спектр (тот же образец при другом pH/дозе/времени)
    :param doc_sample: DOC образца для нормировки
    :param doc_ref: DOC опорного спектра
    :param reference_wavelength: длина волны обнуления (``None`` — не обнулять)
    :return: DataFrame с колонкой ``DAS``
    """
    sample_series = as_series(sample, column)
    reference_series = as_series(reference, column)

    common = sample_series.index.intersection(reference_series.index)
    if common.size < 5:
        raise ValueError("У спектров меньше 5 общих длин волн")
    common = pd.Index(np.sort(np.asarray(common, dtype=float)), name="wavelength")

    sample_values = sample_series.loc[common].to_numpy(dtype=float)
    reference_values = reference_series.loc[common].to_numpy(dtype=float)

    if doc_sample:
        sample_values = sample_values / float(doc_sample)
    if doc_ref:
        reference_values = reference_values / float(doc_ref)

    das = sample_values - reference_values
    if reference_wavelength is not None:
        das = das - float(np.interp(reference_wavelength, common.to_numpy(dtype=float), das))

    result = DataFrame({"DAS": das}, index=common)
    result.attrs["reference_wavelength"] = reference_wavelength
    result.attrs["doc_sample"] = doc_sample
    result.attrs["doc_ref"] = doc_ref
    return result


def fit_das_bands(das: Any, centers: Sequence[float] = DAS_BAND_CENTERS,
                  widths: Sequence[float] = DAS_BAND_WIDTHS,
                  with_baseline: bool = True,
                  column: Optional[str] = None) -> Dict[str, Any]:
    """Разложение DAS на гауссовы полосы с фиксированными центрами и ширинами.

    Решается линейная задача наименьших квадратов: амплитуды полос (могут быть
    отрицательными) плюс, при необходимости, линейная базовая линия ``b0 + b1·λ``.

    :param das: DataFrame/Series дифференциального спектра
    :param centers: положения полос, нм
    :param widths: полуширины полос, нм
    :param with_baseline: добавлять линейную базовую линию
    :return: словарь ``bands`` (DataFrame), ``r2``, ``rmse``, ``baseline``
    """
    if len(centers) != len(widths):
        raise ValueError("centers и widths должны быть одной длины")

    series = as_series(das, column)
    wavelength = series.index.to_numpy(dtype=float)
    values = series.to_numpy(dtype=float)

    columns = [np.exp(-0.5 * ((wavelength - c) / w) ** 2) for c, w in zip(centers, widths)]
    names = [f"band_{int(c)}" for c in centers]
    if with_baseline:
        columns.extend([np.ones_like(wavelength), wavelength - wavelength.mean()])
        names.extend(["baseline_offset", "baseline_slope"])

    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    fitted = design @ coefficients

    amplitudes = coefficients[:len(centers)]
    bands = DataFrame({
        "center_nm": np.asarray(centers, dtype=float),
        "width_nm": np.asarray(widths, dtype=float),
        "amplitude": amplitudes,
        "area": amplitudes * np.asarray(widths, dtype=float) * np.sqrt(2.0 * np.pi),
    })

    result: Dict[str, Any] = {
        "bands": bands,
        "r2": r2_score(values, fitted),
        "rmse": float(np.sqrt(np.mean((values - fitted) ** 2))),
        "baseline": None,
    }
    if with_baseline:
        result["baseline"] = {
            "offset": float(coefficients[-2]),
            "slope_per_nm": float(coefficients[-1]),
        }
    return result


# ---------------------------------------------------------------------------
# 5. Производные
# ---------------------------------------------------------------------------

