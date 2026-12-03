"""Общие фикстуры для тестов УФ-пакета.

Синтетика строится так, чтобы истинные значения наклона и полос были известны
аналитически — это позволяет проверять алгоритмы, а не только отсутствие ошибок.
"""

import matplotlib

matplotlib.use("Agg", force=True)

import numpy as np
import pandas as pd
import pytest

WAVELENGTH = np.arange(240.0, 701.0, 1.0)
EXP_SLOPE = 0.017


def make_spectrum(values, wavelength=WAVELENGTH, name="absorption", **attrs):
    """Собирает УФ-спектр: индекс — длины волн, один столбец данных."""
    frame = pd.DataFrame(
        {name: np.asarray(values, dtype=float)},
        index=pd.Index(np.asarray(wavelength, dtype=float), name="wavelength"),
    )
    frame.attrs.update(attrs)
    return frame


def exponential(slope=EXP_SLOPE, a0=1.2, l_ref=250.0, offset=0.0, wavelength=WAVELENGTH):
    """Чистая экспонента a(λ) = a0·exp(−S(λ−λ0)) + K."""
    return a0 * np.exp(-slope * (wavelength - l_ref)) + offset


@pytest.fixture
def wavelength():
    return WAVELENGTH.copy()


@pytest.fixture
def spectrum_factory():
    return make_spectrum


@pytest.fixture
def exponential_spectrum():
    return make_spectrum(exponential(), recall=True)


@pytest.fixture
def humic_spectrum():
    """Правдоподобный спектр ГВ: экспонента + полосы 278 и 350 нм."""
    values = (
        0.85 * np.exp(-0.016 * (WAVELENGTH - 250.0))
        + 0.10 * np.exp(-0.5 * ((WAVELENGTH - 278.0) / 16.0) ** 2)
        + 0.05 * np.exp(-0.5 * ((WAVELENGTH - 350.0) / 30.0) ** 2)
        + 0.003
    )
    return make_spectrum(values, recall=True)
