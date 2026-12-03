"""Базовые помощники: приведение данных, R², проверка калибровки."""

import numpy as np
import pandas as pd
import pytest

from HumSpectra.ultraviolet import (
    as_series,
    check_recall_flag,
    estimate_log_slope,
    frame_from,
    r2_score,
)


def test_as_series_sorts_and_casts(wavelength):
    frame = pd.DataFrame({"absorption": [3.0, 1.0, 2.0]},
                         index=pd.Index([300.0, 200.0, 250.0], name="wavelength"))
    series = as_series(frame)

    assert list(series.index) == [200.0, 250.0, 300.0]
    assert series.dtype == float
    assert series.index.name == "wavelength"


def test_as_series_drops_duplicate_wavelengths():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]},
                         index=pd.Index([200.0, 200.0, 300.0]))
    series = as_series(frame)

    assert list(series.index) == [200.0, 300.0]
    assert series.iloc[0] == 1.0


def test_as_series_rejects_non_frame():
    with pytest.raises(TypeError):
        as_series([1, 2, 3])


def test_as_series_rejects_empty_frame():
    with pytest.raises(ValueError):
        as_series(pd.DataFrame())


def test_frame_from_preserves_attrs_and_index(spectrum_factory):
    template = spectrum_factory([1.0, 2.0, 3.0], wavelength=[240.0, 250.0, 260.0],
                                sample_id="S1")
    frame = frame_from(np.array([4.0, 5.0, 6.0]), template)

    assert list(frame.index) == [240.0, 250.0, 260.0]
    assert frame.attrs["sample_id"] == "S1"
    assert frame.iloc[:, 0].tolist() == [4.0, 5.0, 6.0]


def test_r2_score_perfect_and_constant():
    y = np.array([1.0, 2.0, 3.0])
    assert r2_score(y, y) == pytest.approx(1.0)
    assert np.isnan(r2_score(np.zeros(3), np.zeros(3)))


def test_check_recall_flag_true():
    frame = pd.DataFrame({"a": [1.0]})
    frame.attrs["recall"] = True
    assert check_recall_flag(frame) is True


def test_check_recall_flag_false_raises():
    frame = pd.DataFrame({"a": [1.0]})
    frame.attrs["recall"] = False
    with pytest.raises(ValueError):
        check_recall_flag(frame)


def test_check_recall_flag_debug_bypasses():
    frame = pd.DataFrame({"a": [1.0]})
    frame.attrs.update({"recall": False, "debug": True})
    assert check_recall_flag(frame) is True


def test_estimate_log_slope():
    wavelength = np.arange(240.0, 701.0)
    values = 1.2 * np.exp(-0.017 * (wavelength - 250.0))
    assert estimate_log_slope(wavelength, values) == pytest.approx(0.017, rel=1e-3)
    assert estimate_log_slope(wavelength, np.zeros_like(wavelength)) == 0.01
