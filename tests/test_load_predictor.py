"""Многомерный load-предиктор (unit)."""
import numpy as np
import pandas as pd

from HumSpectra.mass_spectra.pipeline.load_predictor import (
    DEFAULT_FEATURES, feature_frame, fit_load_predictor,
)


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.array(["d1", "d2", "d3"])[np.arange(n) % 3]
    tic = 10 ** rng.uniform(9.5, 11.5, n)
    mx = tic * 10 ** rng.uniform(-3.0, -1.5, n)
    ns = rng.choice([100, 150, 200, 250], n)
    npeaks = rng.integers(500, 5000, n)
    sum_int = tic * rng.uniform(0.2, 0.8, n)
    off = {"d1": 1.0, "d2": 2.0, "d3": 3.0}
    y = np.array([off[d] for d in dates]) + 0.6 * (np.log10(tic / ns) - 9.0) \
        - 0.2 * (np.log10(mx / ns) - 6.0) + rng.normal(0, 0.02, n)
    return pd.DataFrame(dict(date=dates, tic=tic, max_intensity=mx, ns=ns,
                             n_peaks=npeaks, sum_intensity=sum_int, corr_median=y))


def test_feature_frame():
    f = feature_frame(_data(5))
    for c in DEFAULT_FEATURES:
        assert c in f.columns
    assert np.isfinite(f["log_tic_per_scan"]).all()


def test_fit_and_predict():
    df = _data()
    m = fit_load_predictor(df)
    assert m.n == len(df)
    assert m.rms < 0.15
    row = feature_frame(df.iloc[[0]]).iloc[0].to_dict()
    p = m.predict(row, str(df.iloc[0]["date"]))
    assert abs(p - df.iloc[0]["corr_median"]) < 0.3
